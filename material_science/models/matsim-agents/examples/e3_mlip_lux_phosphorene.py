"""E3-MLIP phosphorene exploration on OLCF Lux (ROCm/MI355X GPUs).

Lux-native port of the LLM-guided E3-MLIP campaign documented in the
upstream matsim-agents repo's five-step Perlmutter reproduction guide
(``examples/workflows/e3-mlip-5000-three-iteration-reproduction.txt``,
work/e3-generation-feasibility-recovery branch). That guide targets NERSC
Perlmutter (Copilot LLM provider, SLURM/NERSC account QOS, 64 physical
A100 GPU workers, a 768-GPU-hour cap). This recipe reuses the same
underlying generation/relaxation/SOAP/LLM-feedback building blocks
(``benchmarks.e3.structure_generation``, ``matsim_agents.backends.mlip``,
``matsim_agents.campaign.registry``) but with Lux-appropriate orchestration:
no SLURM job array, GPU-parallel dispatch via the existing node-local
``MLIPWorkerPool`` across one node's GPUs, and muse-spark (this site's
Ignite-hosted vLLM proxy) instead of Copilot.

Scope of this first pass, deliberately narrower than the upstream protocol:
  - One material only (phosphorene -- smallest/fastest of the six E3 classes,
    chosen to validate the mechanical pipeline before extending to the rest).
  - structures_per_round is a small, explicit default (see
    MATSIM_E3_LUX_STRUCTURES_PER_ROUND below), NOT the upstream 64 or 5000 --
    raising it requires a deliberate, separate decision once GPU relaxation
    throughput for this material is better characterized (see "Known
    limitation" below).
  - Rule-based OR LLM-guided action selection; this script only implements
    a single fixed per-round generation action (bounded in-plane strain),
    not the full multi-action allow-listed catalog production.py uses.

Known limitation (measured on Lux, not yet root-caused): with
relax_cell=True (required to match the upstream phosphorene protocol, which
relaxes the in-plane cell with native stress and vacuum held fixed), FIRE
steps for this material take roughly 10-12s each on Lux's MI355X GPUs --
not the ~0.02s/step flat cost measured for fixed-cell relaxation of the same
checkpoint on the same hardware. The cause is NOT finite-difference stress
(MACE's checkpoint-family calculator implements 'stress' natively, confirmed
directly; the numerical-stress wrapper takes the cheap native-stress path).
The most likely explanation is CPU-side neighbor-list reconstruction cost
when the cell changes every step, compounded by running multiple GPU
workers concurrently on one node's CPU cores -- not confirmed by profiling.
Net effect: within the upstream protocol's own max_optimization_seconds=60
per-task budget, phosphorene candidates typically complete only 4-7 steps
and terminate via "optimization_time_limit" far from convergence (residual
forces ~1.5-1.7 eV/A, vs. fmax=0.02 eV/A). This is disclosed, not hidden:
do not report phosphorene relaxations from this recipe as converged minima
without checking each result's `termination_reason` and `converged` fields.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from benchmarks.e3.structure_generation import generate_structures
from matsim_agents.backends.llm.provider import get_chat_model
from matsim_agents.backends.llm.replies import invoke_model
from matsim_agents.backends.mlip.pool import MLIPWorkerPool, WorkerSlot
from matsim_agents.backends.mlip.relaxation import RelaxStructureInput
from matsim_agents.campaign.registry import soap_descriptor, soap_novelty

MATERIAL = "phosphorene"
FORMULA = "P"
SOAP_SPECIES = ["P"]
SOAP_NOVELTY_CUTOFF = 0.0001
ROUNDS = 3
BASE_SEED = 20261114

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


def build_llm(model: str, base_url: str):
    return get_chat_model(
        provider="vllm",
        model=model,
        base_url=base_url,
        api_key=os.environ["MATSIM_VLLM_API_KEY"],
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


def run(
    model: str,
    base_url: str,
    output_root: Path,
    checkpoint_path: str,
    structures_per_round: int,
    n_gpus: int,
) -> None:
    output_root.mkdir(parents=True, exist_ok=False)
    run_json_path = output_root / "run.json"

    verify_checkpoint(checkpoint_path)
    llm = build_llm(model, base_url)
    pool = build_pool(n_gpus)

    history = [SystemMessage(content=SYSTEM_PROMPT)]
    history.append(
        HumanMessage(
            content="Propose an initial hypothesis for stable phosphorene "
            "structures before round 1."
        )
    )
    data = {
        "material": MATERIAL,
        "formula": FORMULA,
        "model": model,
        "base_url": base_url,
        "structures_per_round": structures_per_round,
        "n_gpus": n_gpus,
        "status": "running",
        "rounds": [],
    }

    try:
        initial_hypothesis = ask_llm(llm, history)
    except Exception:
        data["status"] = "error"
        data["error"] = traceback.format_exc()
        run_json_path.write_text(json.dumps(data, indent=2))
        raise
    history.append(AIMessage(content=initial_hypothesis))
    data["initial_hypothesis"] = initial_hypothesis
    run_json_path.write_text(json.dumps(data, indent=2))

    retained_descriptors: list = []
    cumulative_ranking: list[dict] = []
    cumulative_excluded: list[dict] = []

    try:
        for i in range(ROUNDS):
            round_no = i + 1
            round_dir = output_root / f"round-{round_no:02d}"
            round_record: dict = {"iteration": round_no, "soap": [], "relaxations": []}

            gen_dir = round_dir / "generated"
            gen_dir.mkdir(parents=True)
            action = {
                "action_id": f"phosphorene-round{round_no:02d}",
                "family": "in_plane_strain",
                "formula": FORMULA,
                "size_tier": 16,
                "generator": "2d_template",
                "strain": 0.02,
                "random_seed": BASE_SEED + i,
                "count": structures_per_round,
            }
            candidates = generate_structures(MATERIAL, action, gen_dir)
            round_record["n_generated"] = len(candidates)

            retained_this_round = []
            for cand in candidates:
                descriptor = soap_descriptor(cand["structure_path"], species=SOAP_SPECIES)
                novelty = soap_novelty(descriptor, retained_descriptors)
                retained = novelty > SOAP_NOVELTY_CUTOFF
                round_record["soap"].append(
                    {"structure_path": cand["structure_path"], "novelty": novelty, "retained": retained}
                )
                if retained:
                    retained_descriptors.append(descriptor)
                    retained_this_round.append(cand)

            relax_dir = round_dir / "relax"
            inputs = []
            for j, cand in enumerate(retained_this_round):
                candidate_dir = relax_dir / f"cand-{j:03d}"
                candidate_dir.mkdir(parents=True)
                inputs.append(
                    RelaxStructureInput(
                        structure_path=cand["structure_path"],
                        output_dir=str(candidate_dir),
                        mlip_backend="mace",
                        mace_family="checkpoint",
                        mace_model=checkpoint_path,
                        cell_mask=PHOSPHORENE_CELL_MASK,
                        mlp_device="cuda",
                        **PHOSPHORENE_OPTIMIZER_SETTINGS,
                    )
                )
            outcomes = pool.relax(inputs) if inputs else []

            for cand, outcome in zip(retained_this_round, outcomes, strict=True):
                if outcome.ok:
                    v = outcome.value
                    entry = {
                        "structure_path": cand["structure_path"],
                        "converged": v.converged,
                        "termination_reason": v.termination_reason,
                        "num_steps": v.num_steps,
                        "final_energy_eV": v.final_energy_eV,
                        "final_max_force_eV_per_A": v.final_max_force_eV_per_A,
                    }
                    round_record["relaxations"].append(entry)
                    if v.converged:
                        natoms = 16
                        cumulative_ranking.append(
                            {
                                "structure_path": v.optimized_structure_path,
                                "energy_per_atom_eV": v.final_energy_eV / natoms,
                                "converged": True,
                            }
                        )
                    else:
                        cumulative_excluded.append(
                            {
                                "structure_path": cand["structure_path"],
                                "reason": v.termination_reason,
                            }
                        )
                else:
                    round_record["relaxations"].append(
                        {"structure_path": cand["structure_path"], "converged": False, "error": repr(outcome.error)}
                    )
                    cumulative_excluded.append(
                        {"structure_path": cand["structure_path"], "reason": repr(outcome.error)}
                    )

            cumulative_ranking.sort(key=lambda r: r["energy_per_atom_eV"])
            round_record["ranking"] = list(cumulative_ranking)
            round_record["excluded_unconverged"] = list(cumulative_excluded)

            feedback = (
                f"Round {round_no} results:\n"
                f"{json.dumps(round_record, indent=2)}\n"
                "Revise your hypothesis given this evidence."
            )
            history.append(HumanMessage(content=feedback))
            revised_hypothesis = ask_llm(llm, history)
            history.append(AIMessage(content=revised_hypothesis))
            round_record["revised_hypothesis"] = revised_hypothesis

            data["rounds"].append(round_record)
            run_json_path.write_text(json.dumps(data, indent=2))
            print(
                f"round {round_no}: generated={len(candidates)} retained={len(retained_this_round)} "
                f"converged={sum(1 for r in round_record['relaxations'] if r.get('converged'))}"
            )
    except Exception:
        data["status"] = "error"
        data["error"] = traceback.format_exc()
        run_json_path.write_text(json.dumps(data, indent=2))
        raise
    finally:
        pool.close()

    data["status"] = "completed"
    run_json_path.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["le-chonk", "muse-spark"])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, help="Path to the verified MACE-OMAT-0-medium checkpoint.")
    parser.add_argument(
        "--structures-per-round",
        type=int,
        default=int(os.environ.get("MATSIM_E3_LUX_STRUCTURES_PER_ROUND", "8")),
    )
    parser.add_argument("--gpus", type=int, default=int(os.environ.get("MATSIM_E3_LUX_GPUS", "8")))
    args = parser.parse_args()

    t0 = time.time()
    run(
        args.model,
        args.base_url,
        args.output,
        args.checkpoint,
        args.structures_per_round,
        args.gpus,
    )
    print(f"done in {time.time() - t0:.1f}s")
