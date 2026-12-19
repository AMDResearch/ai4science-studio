"""Bounded QE finite-displacement probes inside the existing AL label loop."""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from matsim_agents.workflows.active_learning import ALConfig
from matsim_agents.workflows.active_learning.labelling import _completed_dft_count
from matsim_agents.workflows.active_learning.loop import run_active_learning
from matsim_agents.workflows.active_learning.magnetic_states import (
    expand_magnetic_states,
    fit_states_to_budget,
)


def probe_candidates(selected, *, remaining: int, magnetism=None, displacement_A: float = 0.01):
    """Keep AL selections and add a paired displacement if the DFT cap permits."""
    if not selected or len(selected) + 2 > remaining:
        return selected
    parent = next((candidate for candidate in selected if len(candidate.atoms) == 54), None)
    if parent is None:
        return selected
    probes = []
    for sign, label in ((1, "plus"), (-1, "minus")):
        atoms = parent.atoms.copy()
        atoms.calc = None
        positions = atoms.get_positions()
        positions[0, 0] += sign * displacement_A
        atoms.set_positions(positions)
        atoms.info.update(sampling_method="qe_local_curvature", phonon_parent_id=parent.candidate_id,
                          phonon_displacement_A=sign * displacement_A)
        probes.append(replace(parent, candidate_id=f"{parent.candidate_id}-curvature-{label}",
                              atoms=atoms, sampling_method="qe_local_curvature", parent_id=parent.candidate_id,
                              uncertainty=None))
    trial = selected + probes
    if magnetism is not None:
        expanded = expand_magnetic_states(trial, magnetism)
        kept = fit_states_to_budget(expanded, remaining)
        groups = {candidate.metadata["magnetic_parent_candidate_id"] for candidate in kept}
        if not {candidate.candidate_id for candidate in trial} <= groups:
            return selected
    return trial


def curvature_report(selected, results, *, displacement_A: float = 0.01) -> dict:
    """Infer one local force-constant element only when both QE labels converged."""
    by_id = {candidate.candidate_id: result for candidate, result in zip(selected, results, strict=True)}
    parents = [candidate for candidate in selected if candidate.sampling_method == "qe_local_curvature"]
    if not parents:
        return {"status": "not_sampled"}
    parent_id = parents[0].parent_id

    def label(base):
        matches = [result for name, result in by_id.items() if name == base or name == f"{base}-nonmagnetic"]
        return matches[0] if len(matches) == 1 else None

    pairs = {sign: label(f"{parent_id}-curvature-{sign}") for sign in ("plus", "minus")}
    if any(pairs[sign] is None or not pairs[sign].converged or pairs[sign].forces_eV_per_A is None
           for sign in pairs):
        return {"status": "incomplete", "parent_id": parent_id}
    plus = np.asarray(pairs["plus"].forces_eV_per_A, dtype=float)
    minus = np.asarray(pairs["minus"].forces_eV_per_A, dtype=float)
    if plus.shape != minus.shape or plus.ndim != 2 or plus.shape[1] != 3 or not np.isfinite(plus).all() or not np.isfinite(minus).all():
        return {"status": "incomplete", "parent_id": parent_id}
    stiffness = float(-(plus[0, 0] - minus[0, 0]) / (2 * displacement_A))
    parent = label(parent_id)
    reference_forces = (None if parent is None or not parent.converged or parent.forces_eV_per_A is None
                        else np.asarray(parent.forces_eV_per_A, dtype=float))
    stationary = (reference_forces is not None and reference_forces.shape == plus.shape
                  and np.isfinite(reference_forces).all()
                  and np.max(np.linalg.norm(reference_forces, axis=1)) <= 0.01)
    return {"status": "local_curvature_only", "parent_id": parent_id, "stiffness_eV_per_A2": stiffness,
            "request_more_data": stiffness < 0, "stationary_reference": bool(stationary),
            "displacement_A": displacement_A,
            "limitation": "One local Hessian element at an MD geometry; not a phonon spectrum or a stability verdict."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--tier", type=int, required=True)
    args = parser.parse_args()
    cfg = ALConfig.from_yaml(args.config)
    fanout = os.environ.get("AL_FANOUT_DIR")
    if fanout:
        from dft_escalation import authorize, capture
        if os.environ.get("AL_PILOT_ROLE") == "explore":
            def pool_candidates(candidates, scores, limit):
                return capture(cfg, candidates, scores, fanout, args.tier, cfg.loop.out_dir)
            logging.basicConfig(level=logging.INFO)
            run_active_learning(cfg, candidate_selector=pool_candidates)
            return
        authorize(cfg, fanout, cfg.loop.out_dir)
        logging.basicConfig(level=logging.INFO)
        run_active_learning(cfg)
        return
    report = Path(cfg.loop.out_dir) / "qe-local-curvature.json"
    cap = cfg.loop.max_dft_calculations
    enabled = args.tier == 54 and cap is not None and cap >= 8
    if enabled:
        cfg.acquisition.n_select = min(cfg.acquisition.n_select, cap // 2 - 2)

    def expand(selected):
        if not enabled:
            return selected
        remaining = cap - _completed_dft_count(cfg, Path(cfg.loop.out_dir))
        return probe_candidates(selected, remaining=remaining, magnetism=cfg.magnetism)

    def record(selected, results):
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(curvature_report(selected, results), indent=2) + "\n")
        return selected, results

    logging.basicConfig(level=logging.INFO)
    run_active_learning(cfg, candidate_expander=expand, result_filter=record)


if __name__ == "__main__":
    main()