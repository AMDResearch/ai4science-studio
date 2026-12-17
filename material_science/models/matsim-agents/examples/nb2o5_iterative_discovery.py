"""Nb2O5 three-round matsim-agents discovery smoke test.

Reproduces a documented procedure for this lab's environment:
  1. LLM proposes/revises a hypothesis each round.
  2. Seed generation requests up to one AFLOW-prototype decoration and one
     pyXtal random structure for the target composition.
  3. SOAP descriptors filter out candidates too similar to previously
     retained structures.
  4. Retained candidates get a fixed-cell MACE/FIRE relaxation.
  5. Converged relaxations are ranked by energy per atom; the cumulative
     ranking plus excluded/unconverged results are sent back to the LLM.

Unlike the original NERSC smoke test, this uses the matsim-agents repo's own
discovery/relaxation/SOAP modules directly (no copying of code), and the
LLM step goes through an Ignite-hosted vLLM proxy (le-chonk / muse-spark)
instead of the GitHub Copilot SDK -- this lab's hard constraint is that all
LLM inference must go through that existing deployment, never a new
self-hosted model. DFT and active-learning handoff are not invoked.

Usage:
  IGNITE_TOKEN=... python nb2o5_iterative_discovery.py \
      --model le-chonk --base-url http://127.0.0.1:18180/v1 --output results/nb2o5-...
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from matsim_agents.backends.llm.provider import get_chat_model
from matsim_agents.backends.llm.replies import invoke_model
from matsim_agents.backends.mlip.relaxation import (
    CalculatorCache,
    RelaxStructureInput,
    relax_with_mlip,
)
from matsim_agents.core.composition import parse_composition
from matsim_agents.science.structures.seed_structures import PhaseCandidate, generate_seeds
from matsim_agents.science.thermodynamics.stability import score_stability
from matsim_agents.workflows.candidate_registry import soap_descriptor, soap_novelty

FORMULA = "Nb2O5"
ROUNDS = 3
ROUND_SEEDS = [20261113, 20261114, 20261115]
SOAP_SPECIES = ["Nb", "O"]
# Matches benchmarks/e3/run.py's soap_rule_select: a candidate is a near-duplicate
# if its SOAP novelty to previously retained structures is <= 0.05x the round's
# own median nearest-neighbour novelty (self-pairwise), not a fixed absolute
# number (this file previously used 0.0001, which can reject a whole round).
DUPLICATE_FRACTION_OF_MEDIAN_NN = 0.05
# The original spec requested a 512-token cap, documented as tuned for
# Copilot, which never enforced it. The Ignite vLLM proxy *does* enforce
# max_completion_tokens, and le-chonk/muse-spark are reasoning models that
# spend budget on <think> before the answer -- 512 would almost certainly
# truncate every reply here, so this is raised to 4096 -- documented
# deviation, not a silent one. See recipes/nb2o5-discovery/README.md.
LLM_MAX_TOKENS = 4096
LLM_TIMEOUT_S = 180

SYSTEM_PROMPT = (
    "You are a computational materials scientist proposing and revising a "
    f"scientific hypothesis about stable crystal structures for the "
    f"composition {FORMULA}. Each round you will be shown the structures "
    "generated (at most one AFLOW-prototype decoration and one pyXtal "
    "random structure), whether each passed a SOAP-novelty check against "
    "previously retained structures, the outcome of a fixed-cell MACE/FIRE "
    "relaxation for every retained candidate, and the cumulative "
    "energy-per-atom ranking of every converged relaxation so far "
    "(including candidates excluded as unconverged). Revise your hypothesis "
    "about which phase(s) are most likely stable and what to try next. "
    "Be concise and specific; no DFT or active learning is available in "
    "this smoke test."
)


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


def select_round_candidates(candidates: list[PhaseCandidate]) -> list[PhaseCandidate]:
    """Cap to at most one AFLOW-prototype hit and the (already-capped) pyXtal draw."""
    chosen: list[PhaseCandidate] = []
    proto = next((c for c in candidates if c.source == "prototype"), None)
    if proto is not None:
        chosen.append(proto)
    chosen.extend(c for c in candidates if c.source == "random")
    return chosen


def relax_one(cache: CalculatorCache, structure_path: str, output_dir: Path) -> dict:
    args = RelaxStructureInput(
        structure_path=structure_path,
        # Nested engine MLIP block. The model is fixed: a load failure is an error, not a cue to
        # fall back to another model (that would silently change what the campaign measured).
        mlip={"backend": "mace", "family": "mace_mp", "model": "medium-omat-0", "device": "cpu"},
        optimizer="FIRE",
        maxiter=60,
        maxstep=0.10,
        fmax=0.05,
        relax_cell=False,
        output_dir=str(output_dir),
    )
    return relax_with_mlip(args, calculators=cache)


def run(model: str, base_url: str, output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=False)
    run_json_path = output_root / "run.json"

    composition = parse_composition(FORMULA)
    llm = build_llm(model, base_url)
    cache = CalculatorCache(capacity=1)

    history = [SystemMessage(content=SYSTEM_PROMPT)]
    history.append(
        HumanMessage(
            content=f"Propose an initial hypothesis for stable {FORMULA} phases before round 1."
        )
    )
    data = {
        "formula": FORMULA,
        "model": model,
        "base_url": base_url,
        "status": "running",
        "rounds": [],
        "calculator_loads": 0,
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
    cumulative_candidates: list[PhaseCandidate] = []
    cumulative_converged = []
    cumulative_excluded: list[dict] = []

    for i in range(ROUNDS):
        round_no = i + 1
        round_dir = output_root / f"round-{round_no}"
        round_record: dict = {"iteration": round_no, "generation_sources": [], "soap": [], "relaxations": []}

        try:
            all_candidates = generate_seeds(
                composition,
                str(round_dir / "seeds"),
                n_random=1,
                random_seed=ROUND_SEEDS[i],
            )
            round_candidates = select_round_candidates(all_candidates)
            round_record["generation_sources"] = [c.source for c in round_candidates]

            retained_this_round: list[PhaseCandidate] = []
            descriptors = [
                soap_descriptor(
                    cand.structure_path, species=SOAP_SPECIES, r_cut=6.0, n_max=8, l_max=6
                )
                for cand in round_candidates
            ]
            if len(descriptors) > 1:
                pool_nearest = [
                    soap_novelty(descriptors[i], [d for j, d in enumerate(descriptors) if j != i])
                    for i in range(len(descriptors))
                ]
                duplicate_tol = DUPLICATE_FRACTION_OF_MEDIAN_NN * float(np.median(pool_nearest))
            else:
                duplicate_tol = 0.0  # no pool to measure spread against
            for cand, descriptor in zip(round_candidates, descriptors):
                novelty = soap_novelty(descriptor, retained_descriptors)
                retained = novelty > duplicate_tol
                round_record["soap"].append(
                    {
                        "source": cand.source,
                        "novelty": novelty,
                        "duplicate_tol": duplicate_tol,
                        "retained": retained,
                    }
                )
                if retained:
                    retained_descriptors.append(descriptor)
                    retained_this_round.append(cand)

            for cand in retained_this_round:
                try:
                    result = relax_one(cache, cand.structure_path, round_dir / "relax")
                    round_record["relaxations"].append(
                        {
                            "candidate_id": cand.candidate_id,
                            "converged": result.converged,
                            "num_steps": result.num_steps,
                            "final_max_force_eV_per_A": result.final_max_force_eV_per_A,
                        }
                    )
                    cumulative_candidates.append(cand)
                    if result.converged:
                        cumulative_converged.append(result)
                    else:
                        cumulative_excluded.append(
                            {"candidate_id": cand.candidate_id, "reason": "unconverged"}
                        )
                except Exception as exc:
                    round_record["relaxations"].append(
                        {"candidate_id": cand.candidate_id, "converged": False, "error": str(exc)}
                    )
                    cumulative_excluded.append({"candidate_id": cand.candidate_id, "reason": str(exc)})

            data["calculator_loads"] = cache.loads

            if cumulative_converged:
                report = score_stability(FORMULA, cumulative_converged, candidates=cumulative_candidates)
                ranking = [
                    {
                        "structure_path": p.optimized_structure_path,
                        "energy_per_atom_eV": p.energy_per_atom_eV,
                        "converged": p.converged,
                    }
                    for p in report.ranking
                ]
            else:
                ranking = []
            round_record["ranking"] = ranking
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

        except Exception:
            round_record["error"] = traceback.format_exc()
            data["status"] = "error"
            data["rounds"].append(round_record)
            run_json_path.write_text(json.dumps(data, indent=2))
            raise

        data["rounds"].append(round_record)
        run_json_path.write_text(json.dumps(data, indent=2))
        print(f"round {round_no} feedback received ranked {len(round_record.get('ranking', []))}")

    data["status"] = "completed"
    run_json_path.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Any model id served by the active LLM binding (campaign.yaml llm.bindings), not a fixed list.
    parser.add_argument("--model", required=True, help="LLM model id from the active binding (MATSIM_LLM_MODEL).")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    t0 = time.time()
    run(args.model, args.base_url, args.output)
    print(f"done in {time.time() - t0:.1f}s")
