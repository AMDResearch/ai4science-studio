"""E3-MLIP phosphorene exploration on OLCF Lux (ROCm/MI355X GPUs).

Lux-native port of the LLM-guided E3-MLIP campaign documented in the
upstream matsim-agents repo's five-step Perlmutter reproduction guide
(``examples/workflows/e3-mlip-5000-three-iteration-reproduction.txt``,
work/e3-generation-feasibility-recovery branch). That guide targets NERSC
Perlmutter (Copilot LLM provider, SLURM/NERSC account QOS, 64 physical
A100 GPU workers, a 768-GPU-hour cap). This recipe reuses the same
underlying generation/relaxation/SOAP/LLM-feedback building blocks
(``benchmarks.e3.structure_generation``, ``matsim_agents.backends.mlip``,
``matsim_agents.workflows.candidate_registry``) but with Lux-appropriate orchestration:
no SLURM job array, GPU-parallel dispatch via the existing node-local
``MLIPWorkerPool`` across one node's GPUs, and muse-spark (this site's
Ignite-hosted vLLM proxy) instead of Copilot.

Scope of this first pass, deliberately narrower than the upstream protocol:
  - One material only (phosphorene -- smallest/fastest of the six E3 classes,
    chosen to validate the mechanical pipeline before extending to the rest).
  - Rule-based (not LLM-guided) action selection: each round cycles a
    fixed PHOSPHORENE_GENERATION_CATALOG (both allotropes x {strain,
    reconstruction}), mirroring production.py's family/operation breadth
    for phosphorene, rather than production's full LLM-selectable catalog
    across all six E3 materials.

Login-node / compute-node split (required -- see recipes/e3-mlip-lux/README.md):
Lux's Ignite vLLM proxy (muse-spark) is only reliably reachable for POST
requests from the login node; compute nodes 503 on POST even though GET
works (kubectl port-forward tunnel limitation, not fixable from here). `srun`
is also not reachable from inside this recipe's Apptainer overlay container
(confirmed: no /usr/bin/srun, no munge socket bind). So this script does NOT
run as one long-lived process spanning both the LLM calls and the GPU
relaxation. Instead it exposes four stateless, file-driven stages invoked
separately by run_e3_mlip_lux.sh's round loop:
  --stage init       (login node, in a container) seed the LLM history.
  --stage generate   (login node, in a container) generate + SOAP-filter one
                      round's candidates; emit relax_inputs.json.
  --stage relax      (compute node, srun + --rocm container) relax
                      relax_inputs.json -> relax_outputs.json. No LLM, no
                      network needed.
  --stage finish     (login node, in a container) merge relax outcomes, rank,
                      call the LLM for a revised hypothesis, append to
                      run.json.
All stage-to-stage state travels through state.json (LLM history + the
cumulative SOAP/ranking state) and round-dir JSON files on disk -- nothing is
kept in process memory across stages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from benchmarks.e3.structure_generation import GenerationExhausted, generate_structures
from matsim_agents.backends.llm.provider import get_chat_model
from matsim_agents.backends.llm.replies import invoke_model
from matsim_agents.backends.mlip.pool import MLIPWorkerPool, WorkerSlot
from matsim_agents.backends.mlip.relaxation import RelaxStructureInput
from matsim_agents.workflows.candidate_registry import soap_descriptor, soap_novelty

MATERIAL = "phosphorene"
FORMULA = "P"
SOAP_SPECIES = ["P"]
# Matches benchmarks/e3/run.py's soap_rule_select / protocol.yaml's
# duplicate_fraction_of_median_nn: 0.05 -- a candidate is a near-duplicate if
# its SOAP novelty to the reference set is <= 0.05x the *generated pool's own*
# median nearest-neighbour novelty (self-pairwise), not a fixed absolute
# number. A fixed cutoff (this file previously used 0.0001) can reject every
# candidate in a round if the pool's natural novelty spread sits below it, as
# happened here -- the relative rule is the real upstream policy (confirmed
# by reading soap_novelty() in matsim_agents/workflows/candidate_registry.py: it returns
# a raw cosine-based distance with no built-in thresholding at all).
DUPLICATE_FRACTION_OF_MEDIAN_NN = 0.05
ROUNDS = 3
BASE_SEED = 20261114

# Multi-action generation catalog, mirroring the family/operation breadth
# upstream production.py uses for phosphorene (benchmarks/e3/production.py
# MATERIALS["phosphorene"]: both allotropes x {in_plane_strain,
# symmetry_distinct_distortion} -- rather than this script's original single
# fixed (black allotrope, strain=0.02) action, whose structure space tops
# out at ~13-14 uniques regardless of attempt count (pymatgen
# StructureMatcher treats most <=2%-strain variants as symmetry-equivalent).
# strain=0.05 is _random_strain's hard max (benchmarks/e3/structure_generation.py)
# and empirically clears the exhaustion ceiling entirely (verified: 100/100
# unique at strain=0.05 vs. "exhausted at 13" at strain=0.02); the
# reconstruction operation (collective 0.04-0.08 A in-plane displacement) is
# independently diverse and was verified the same way. Allotrope-only
# (no strain/defect) is excluded from this catalog: it is fully
# deterministic (1 unique structure) regardless of count, so it cannot
# contribute to reaching a structures_per_round target.
PHOSPHORENE_GENERATION_CATALOG = [
    # (label, family, strain, defect)
    # Strain spread across Max's reviewed 3-5% in-plane range for phosphorene
    # (not a flat value) -- the generator's _random_strain takes a single
    # fixed magnitude per call, so the range is covered by low/high actions
    # rather than per-candidate sampling.
    ("black_strain_lo", "black_phosphorene", 0.03, None),
    ("black_strain_hi", "black_phosphorene", 0.05, None),
    ("blue_strain_lo", "blue_phosphorene", 0.03, None),
    ("blue_strain_hi", "blue_phosphorene", 0.05, None),
    ("black_reconstruction", "black_phosphorene", None, "reconstruction"),
    ("blue_reconstruction", "blue_phosphorene", None, "reconstruction"),
]

# Exact production.py OPTIMIZER_SETTINGS for phosphorene (upstream
# benchmarks/e3/production.py OPTIMIZER_SETTINGS + phosphorene_cell_mask),
# not matsim_agents.backends.mlip.relaxation.RelaxStructureInput's class
# defaults (which differ: relative_increase_threshold defaults to 0.2, not
# None; max_optimization_seconds defaults to None, not 60). Reusing the
# upstream constants verbatim here rather than re-deriving them so a
# protocol change upstream is a visible diff against this file, not a
# silent divergence.
PHOSPHORENE_OPTIMIZER_SETTINGS = dict(
    optimizer="FIRE",
    maxiter=500,
    maxstep=0.05,
    fmax=0.02,
    relax_cell=True,
    stress_tolerance_eV_per_A3=None,
    relative_increase_threshold=None,
    max_cell_step_strain=None,
    max_cell_total_strain=None,
    max_optimization_seconds=60,
    require_native_stress=True,
)
PHOSPHORENE_CELL_MASK = (True, True, False, False, False, True)

MACE_CHECKPOINT_SHA256 = "d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a"

# The upstream 5000-structure collaborator profile documents an 8192-token
# cap on the LLM feedback step (scientific-objectives.yaml
# llm_guided_configuration). Raised here per this lab's guidance that the
# Ignite vLLM proxy can serve up to 32768 completion tokens -- muse-spark is
# a reasoning model that spends budget on <think> before the answer, same
# rationale as nb2o5-discovery's LLM_MAX_TOKENS deviation (documented there
# as a raise from 512 to 4096 for the same reason, smaller scale).
LLM_MAX_TOKENS = 32768
LLM_TIMEOUT_S = 240

SYSTEM_PROMPT = (
    "You are a computational materials scientist exploring stable "
    "phosphorene (elemental P, 2D black-phosphorus allotrope) structures "
    "with a frozen MACE-OMAT-0 medium interatomic potential. Each round you "
    "will be shown the generated candidates (bounded in-plane strain "
    "variants of a 16-atom black-phosphorene supercell), whether each "
    "passed a SOAP-novelty check against previously retained structures, "
    "the outcome of a cell-relaxed MACE/FIRE relaxation for every retained "
    "candidate (including whether it actually converged within the "
    "per-task time budget, since 2D in-plane cell relaxation can be slow "
    "to converge on this hardware), and the cumulative energy-per-atom "
    "ranking of every converged relaxation so far. Revise your hypothesis "
    "about which generated structures are closest to a stable minimum and "
    "what to try next. Be concise and specific; no DFT or active learning "
    "is available in this exploration pass."
)

_ROLE_TO_CLS = {"system": SystemMessage, "human": HumanMessage, "ai": AIMessage}
_CLS_TO_ROLE = {SystemMessage: "system", HumanMessage: "human", AIMessage: "ai"}


def _history_to_json(history: list[BaseMessage]) -> list[dict]:
    return [{"role": _CLS_TO_ROLE[type(m)], "content": m.content} for m in history]


def _history_from_json(blob: list[dict]) -> list[BaseMessage]:
    return [_ROLE_TO_CLS[entry["role"]](content=entry["content"]) for entry in blob]


def _llm_api_key() -> str:
    """The active binding's key: AI4S_LLM_KEY_ENV (set by tools/hpc/campaign_launch.sh), else IGNITE_TOKEN, else MATSIM_VLLM_API_KEY (the shell wrapper exports the latter)."""
    names = [n for n in (os.environ.get("AI4S_LLM_KEY_ENV"), "IGNITE_TOKEN", "MATSIM_VLLM_API_KEY") if n]
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    raise RuntimeError("no LLM key: set " + " or ".join(dict.fromkeys(names)))


def build_llm(model: str, base_url: str):
    return get_chat_model(
        provider="vllm",
        model=model,
        base_url=base_url,
        api_key=_llm_api_key(),
        max_tokens=LLM_MAX_TOKENS,
        request_timeout=LLM_TIMEOUT_S,
        temperature=0.0,
    )


def ask_llm(llm, history: list) -> str:
    reply = invoke_model(llm, history)
    return reply.text


def verify_checkpoint(checkpoint_path: str) -> None:
    got = hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()
    if got != MACE_CHECKPOINT_SHA256:
        raise ValueError(
            f"MACE checkpoint sha256 mismatch: expected {MACE_CHECKPOINT_SHA256}, got {got}"
        )


def build_pool(n_gpus: int) -> MLIPWorkerPool:
    slots = [WorkerSlot(device=i, env={"ROCR_VISIBLE_DEVICES": str(i)}) for i in range(n_gpus)]
    return MLIPWorkerPool(slots)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2))


# --------------------------------------------------------------------------
# --stage init: seed the LLM history with an initial hypothesis. Login node.
# --------------------------------------------------------------------------
def stage_init(model: str, base_url: str, output_root: Path, structures_per_round: int, n_gpus: int) -> None:
    output_root.mkdir(parents=True, exist_ok=False)
    llm = build_llm(model, base_url)
    history: list[BaseMessage] = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content="Propose an initial hypothesis for stable phosphorene "
            "structures before round 1."
        ),
    ]
    initial_hypothesis = ask_llm(llm, history)
    history.append(AIMessage(content=initial_hypothesis))

    state = {
        "history": _history_to_json(history),
        "retained_descriptors": [],
        "cumulative_ranking": [],
        "cumulative_excluded": [],
    }
    _write_json(output_root / "state.json", state)
    _write_json(
        output_root / "run.json",
        {
            "material": MATERIAL,
            "formula": FORMULA,
            "model": model,
            "base_url": base_url,
            "structures_per_round": structures_per_round,
            "n_gpus": n_gpus,
            "status": "running",
            "initial_hypothesis": initial_hypothesis,
            "rounds": [],
        },
    )


# --------------------------------------------------------------------------
# --stage generate: generate + SOAP-filter one round. Login node (CPU-only).
# --------------------------------------------------------------------------
def stage_generate(output_root: Path, round_no: int, structures_per_round: int) -> None:
    state = _load_json(output_root / "state.json")
    retained_descriptors = [np.array(d) for d in state["retained_descriptors"]]

    round_dir = output_root / f"round-{round_no:02d}"
    gen_dir = round_dir / "generated"
    gen_dir.mkdir(parents=True)

    # Request headroom above structures_per_round and split it across the
    # multi-action catalog (see PHOSPHORENE_GENERATION_CATALOG), since any
    # single action may come up short of its own per-action share.
    target_total = max(structures_per_round + 8, int(structures_per_round * 1.25))
    per_action_count = -(-target_total // len(PHOSPHORENE_GENERATION_CATALOG))  # ceil div

    candidates = []
    for action_index, (label, family, strain, defect) in enumerate(PHOSPHORENE_GENERATION_CATALOG):
        action_dir = gen_dir / label
        action_dir.mkdir(parents=True, exist_ok=True)
        action = {
            "action_id": f"phosphorene-round{round_no:02d}-{label}",
            "family": family,
            "formula": FORMULA,
            "size_tier": 16,
            "generator": "2d_template",
            "strain": strain,
            "defect": defect,
            "random_seed": BASE_SEED + (round_no - 1) * 10 + action_index,
            "count": per_action_count,
        }
        try:
            candidates.extend(generate_structures(MATERIAL, action, action_dir))
        except GenerationExhausted as exc:
            candidates.extend(exc.records)
        if len(candidates) >= target_total:
            break

    if len(candidates) < structures_per_round:
        raise GenerationExhausted(
            f"Multi-action generation fell short: requested {structures_per_round} "
            f"(target_total={target_total}) but only {len(candidates)} unique "
            f"candidates were produced across {PHOSPHORENE_GENERATION_CATALOG!r}.",
            candidates,
            {"requested": structures_per_round, "target_total": target_total},
        )

    descriptors = [
        soap_descriptor(cand["structure_path"], species=SOAP_SPECIES) for cand in candidates
    ]
    # Relative duplicate threshold: median of each candidate's own
    # nearest-neighbour novelty within the generated pool (self-pairwise,
    # excluding itself), scaled by DUPLICATE_FRACTION_OF_MEDIAN_NN. Mirrors
    # benchmarks/e3/run.py's soap_rule_select exactly.
    pool_nearest = [
        soap_novelty(descriptors[i], [d for j, d in enumerate(descriptors) if j != i])
        for i in range(len(descriptors))
    ]
    duplicate_tol = DUPLICATE_FRACTION_OF_MEDIAN_NN * float(np.median(pool_nearest))

    soap_records = []
    retained_this_round = []
    for cand, descriptor in zip(candidates, descriptors):
        novelty = soap_novelty(descriptor, retained_descriptors)
        retained = novelty > duplicate_tol
        soap_records.append(
            {
                "structure_path": cand["structure_path"],
                "novelty": novelty,
                "duplicate_tol": duplicate_tol,
                "retained": retained,
            }
        )
        if retained:
            retained_descriptors.append(descriptor)
            retained_this_round.append(cand)

    relax_dir = round_dir / "relax"
    relax_dir.mkdir(parents=True, exist_ok=True)
    relax_inputs = []
    candidate_dirs = []
    for j, cand in enumerate(retained_this_round):
        candidate_dir = relax_dir / f"cand-{j:03d}"
        candidate_dir.mkdir(parents=True)
        candidate_dirs.append(str(candidate_dir))
        relax_inputs.append(
            dict(
                structure_path=cand["structure_path"],
                output_dir=str(candidate_dir),
                # Nested engine MLIP block; the checkpoint path is filled in by the relax stage.
                mlip={
                    "backend": "mace",
                    "family": "checkpoint",
                    "model": "__CHECKPOINT_PATH__",
                    "device": "cuda",
                },
                cell_mask=list(PHOSPHORENE_CELL_MASK),
                **PHOSPHORENE_OPTIMIZER_SETTINGS,
            )
        )

    state["retained_descriptors"] = [d.tolist() for d in retained_descriptors]
    _write_json(output_root / "state.json", state)
    _write_json(
        round_dir / "round_record_partial.json",
        {
            "iteration": round_no,
            "n_generated": len(candidates),
            "soap": soap_records,
            "retained_structure_paths": [c["structure_path"] for c in retained_this_round],
        },
    )
    _write_json(relax_dir / "relax_inputs.json", relax_inputs)
    print(f"round {round_no}: generated={len(candidates)} retained={len(retained_this_round)}")


# --------------------------------------------------------------------------
# --stage relax: relax one round's retained candidates. Compute node (GPU).
# No LLM, no state.json, no network dependency at all.
# --------------------------------------------------------------------------
def stage_relax(checkpoint_path: str, n_gpus: int, relax_input_path: Path, relax_output_path: Path) -> None:
    verify_checkpoint(checkpoint_path)
    input_dicts = json.loads(relax_input_path.read_text())
    for d in input_dicts:
        d["mlip"]["model"] = checkpoint_path
    inputs = [RelaxStructureInput(**d) for d in input_dicts]

    results = []
    if inputs:
        pool = build_pool(n_gpus)
        try:
            outcomes = pool.relax(inputs)
        finally:
            pool.close()
        for outcome in outcomes:
            if outcome.ok:
                results.append({"ok": True, "value": outcome.value.model_dump(), "error": None})
            else:
                results.append({"ok": False, "value": None, "error": repr(outcome.error)})
    _write_json(relax_output_path, results)
    print(f"relax: {sum(1 for r in results if r['ok'] and r['value']['converged'])}/{len(results)} converged")


# --------------------------------------------------------------------------
# --stage finish: merge relax outcomes, rank, ask the LLM. Login node.
# --------------------------------------------------------------------------
def stage_finish(model: str, base_url: str, output_root: Path, round_no: int) -> None:
    state = _load_json(output_root / "state.json")
    run_data = _load_json(output_root / "run.json")
    history = _history_from_json(state["history"])
    cumulative_ranking = state["cumulative_ranking"]
    cumulative_excluded = state["cumulative_excluded"]

    round_dir = output_root / f"round-{round_no:02d}"
    partial = _load_json(round_dir / "round_record_partial.json")
    retained_paths = partial.pop("retained_structure_paths")
    relax_outputs = json.loads((round_dir / "relax" / "relax_outputs.json").read_text())

    round_record = dict(partial)
    round_record["relaxations"] = []
    for structure_path, outcome in zip(retained_paths, relax_outputs, strict=True):
        if outcome["ok"]:
            v = outcome["value"]
            round_record["relaxations"].append(
                {
                    "structure_path": structure_path,
                    "converged": v["converged"],
                    "termination_reason": v["termination_reason"],
                    "num_steps": v["num_steps"],
                    "final_energy_eV": v["final_energy_eV"],
                    "final_max_force_eV_per_A": v["final_max_force_eV_per_A"],
                }
            )
            if v["converged"]:
                natoms = 16
                cumulative_ranking.append(
                    {
                        "structure_path": v["optimized_structure_path"],
                        "energy_per_atom_eV": v["final_energy_eV"] / natoms,
                        "converged": True,
                    }
                )
            else:
                cumulative_excluded.append({"structure_path": structure_path, "reason": v["termination_reason"]})
        else:
            round_record["relaxations"].append(
                {"structure_path": structure_path, "converged": False, "error": outcome["error"]}
            )
            cumulative_excluded.append({"structure_path": structure_path, "reason": outcome["error"]})

    cumulative_ranking.sort(key=lambda r: r["energy_per_atom_eV"])
    round_record["ranking"] = list(cumulative_ranking)
    round_record["excluded_unconverged"] = list(cumulative_excluded)

    llm = build_llm(model, base_url)
    feedback = (
        f"Round {round_no} results:\n"
        f"{json.dumps(round_record, indent=2)}\n"
        "Revise your hypothesis given this evidence."
    )
    history.append(HumanMessage(content=feedback))
    revised_hypothesis = ask_llm(llm, history)
    history.append(AIMessage(content=revised_hypothesis))
    round_record["revised_hypothesis"] = revised_hypothesis

    run_data["rounds"].append(round_record)
    if round_no >= ROUNDS:
        run_data["status"] = "completed"
    _write_json(output_root / "run.json", run_data)
    state["history"] = _history_to_json(history)
    state["cumulative_ranking"] = cumulative_ranking
    state["cumulative_excluded"] = cumulative_excluded
    _write_json(output_root / "state.json", state)
    print(
        f"round {round_no}: converged={sum(1 for r in round_record['relaxations'] if r.get('converged'))} "
        f"best_energy_per_atom_eV={cumulative_ranking[0]['energy_per_atom_eV'] if cumulative_ranking else None}"
    )


def mark_error(output_root: Path) -> None:
    run_json_path = output_root / "run.json"
    try:
        run_data = _load_json(run_json_path)
    except FileNotFoundError:
        run_data = {"status": "error", "rounds": []}
    run_data["status"] = "error"
    run_data["error"] = traceback.format_exc()
    _write_json(run_json_path, run_data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", required=True, choices=["init", "generate", "relax", "finish"]
    )
    # Any model id served by the active LLM binding (campaign.yaml llm.bindings), not a fixed list.
    parser.add_argument("--model", help="LLM model id from the active binding (MATSIM_LLM_MODEL).")
    parser.add_argument("--base-url")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", help="Path to the verified MACE-OMAT-0-medium checkpoint.")
    parser.add_argument(
        "--structures-per-round",
        type=int,
        default=int(os.environ.get("MATSIM_E3_LUX_STRUCTURES_PER_ROUND", "8")),
    )
    parser.add_argument("--gpus", type=int, default=int(os.environ.get("MATSIM_E3_LUX_GPUS", "8")))
    parser.add_argument("--round", type=int, help="1-indexed round number (generate/finish stages).")
    parser.add_argument("--relax-input", type=Path, help="relax stage: path to relax_inputs.json")
    parser.add_argument("--relax-output", type=Path, help="relax stage: path to write relax_outputs.json")
    args = parser.parse_args()

    t0 = time.time()
    try:
        if args.stage == "init":
            stage_init(args.model, args.base_url, args.output, args.structures_per_round, args.gpus)
        elif args.stage == "generate":
            stage_generate(args.output, args.round, args.structures_per_round)
        elif args.stage == "relax":
            stage_relax(args.checkpoint, args.gpus, args.relax_input, args.relax_output)
        elif args.stage == "finish":
            stage_finish(args.model, args.base_url, args.output, args.round)
    except Exception:
        if args.stage in ("init", "finish"):
            mark_error(args.output)
        raise
    print(f"stage {args.stage} done in {time.time() - t0:.1f}s")
