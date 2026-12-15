#!/usr/bin/env python3
"""Prepare explicit alloy occupations and engine competing prototypes for comparable phonon studies."""
from __future__ import annotations

import argparse
import hashlib
import json
import itertools
import math
from pathlib import Path

import numpy as np


def alloy_atoms(composition, cells, lattice_parameter, seed):
    from ase.build import bulk
    elements = list(composition)
    fractions = np.array([composition[element] for element in elements], dtype=float)
    if not np.isfinite(fractions).all() or np.any(fractions < 0) or not np.isclose(fractions.sum(), 1, atol=1e-10, rtol=0):
        raise ValueError("alloy fractions must be finite, nonnegative and sum to one")
    if not isinstance(cells, int) or isinstance(cells, bool) or cells < 2:
        raise ValueError("alloy cells must be an integer of at least two")
    atoms = bulk(elements[0], "bcc", a=lattice_parameter, cubic=True).repeat((cells,) * 3)
    raw = fractions * len(atoms)
    counts = np.floor(raw).astype(int)
    for index in np.argsort(-(raw - counts), kind="stable")[:len(atoms) - int(counts.sum())]:
        counts[index] += 1
    symbols = [element for element, count in zip(elements, counts) for _ in range(count)]
    np.random.default_rng(seed).shuffle(symbols)
    atoms.set_chemical_symbols(symbols)
    return atoms


def enumerate_occupations(atoms, maximum):
    symbols = atoms.get_chemical_symbols()
    elements = sorted(set(symbols))
    counts = {element: symbols.count(element) for element in elements}
    total = math.factorial(len(atoms))
    for count in counts.values():
        total //= math.factorial(count)
    if total > maximum:
        raise ValueError(f"exact enumeration needs {total} occupations, above cap {maximum}; use a validated configurational integration method")

    def assign(index, remaining, occupation):
        if index == len(elements) - 1:
            completed = occupation.copy()
            for site in remaining:
                completed[site] = elements[index]
            result = atoms.copy()
            result.set_chemical_symbols(completed)
            yield result
            return
        for selected in itertools.combinations(remaining, counts[elements[index]]):
            updated = occupation.copy()
            for site in selected:
                updated[site] = elements[index]
            yield from assign(index + 1, tuple(site for site in remaining if site not in selected), updated)

    yield from assign(0, tuple(range(len(atoms))), symbols)


def main():
    from ase.filters import FrechetCellFilter
    from ase.io import write
    from ase.optimize import BFGS
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.backends.mlip.gate import model_hash
    from matsim_agents.science.thermodynamics.competing_phases import generate_candidates

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--mlip-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--relax", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    model = load_mlip_config(args.mlip_config)
    identity = model_hash(model)
    candidates = []
    names = set()
    complete = plan.get("configurational_sampling", "representative") == "exact_finite_cell"
    if plan.get("configurational_sampling", "representative") not in ("representative", "exact_finite_cell"):
        raise ValueError("unknown configurational sampling method")
    for composition in plan["alloys"]:
        if composition["name"] in names:
            raise ValueError("duplicate alloy name")
        names.add(composition["name"])
        seeds = plan["seeds"] if not complete else [plan["seeds"][0]]
        for seed in seeds:
            atoms = alloy_atoms(composition["composition"], plan["cells"], plan["lattice_parameter_A"], seed)
            if complete:
                for index, occupied in enumerate(enumerate_occupations(atoms, plan["maximum_configurations"])):
                    candidates.append((f"alloy-{composition['name']}-occupation{index}", "bcc", "exact-finite-cell-occupation", occupied))
            else:
                candidates.append((f"alloy-{composition['name']}-seed{seed}", "bcc", "random-occupation", atoms))
    for candidate in generate_candidates(plan["elements"], unary=plan["unary"], binary=plan["binary"],
                                         pairs=[tuple(pair) for pair in plan["pairs"]]):
        candidates.append((candidate.phase_id.replace(":", "-"), candidate.prototype, "prototype", candidate.atoms))
    calculator = make_mlip_calculator(model) if args.relax else None
    args.out.mkdir(parents=True, exist_ok=True)
    rows, phonon_plan = [], []
    for name, phase, ordering, original in candidates:
        for magnetic in plan["magnetic_states"]:
            atoms = original.copy()
            moments = magnetic["moments_muB"]
            if set(atoms.get_chemical_symbols()) - set(moments):
                raise ValueError("declare magnetic moments explicitly for every species, including zeros")
            pattern = magnetic["pattern"]
            if pattern not in ("uniform", "random_signs", "nonmagnetic"):
                raise ValueError("magnetic patterns must be uniform, random_signs or nonmagnetic")
            if pattern == "nonmagnetic" and any(value != 0 for value in moments.values()):
                raise ValueError("nonmagnetic configurations cannot have nonzero moments")
            values = np.array([moments.get(symbol, 0.0) for symbol in atoms.get_chemical_symbols()])
            if not np.isfinite(values).all():
                raise ValueError("magnetic moments must be finite")
            if pattern == "random_signs":
                values *= np.random.default_rng(magnetic["seed"]).choice([-1, 1], len(atoms))
            atoms.set_initial_magnetic_moments(values)
            label = f"{name}-{magnetic['name']}"
            if Path(label).name != label:
                raise ValueError("configuration labels must be single filenames")
            converged = False
            if args.relax:
                atoms.calc = calculator
                converged = bool(BFGS(FrechetCellFilter(atoms), logfile=str(args.out / f"{label}.log"))
                                 .run(fmax=0.01, steps=plan.get("relax_steps", 1000)))
            path = args.out / f"{label}.extxyz"
            write(path, atoms)
            symbols = atoms.get_chemical_symbols()
            rows.append({"name": label, "structure": str(path.resolve()), "phase": phase,
                         "ordering": ordering, "magnetic_state": magnetic,
                         "relaxed": converged, "model_sha256": identity["model_sha256"],
                         "structure_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "composition": {symbol: symbols.count(symbol) / len(symbols) for symbol in sorted(set(symbols))},
                         "configurational_degeneracy": 1,
                         "configurational_ensemble_complete": ordering == "exact-finite-cell-occupation",
                         "sampling": ("all labelled site occupations explicitly enumerated; unit weights"
                                      if ordering == "exact-finite-cell-occupation"
                                      else "representative candidates, not a complete configurational or magnetic partition")})
            if converged:
                phonon_plan.append({**plan["phonons"], "name": label, "structure": str(path.resolve()),
                                    "phase": phase, "ordering": ordering, "magnetic_state": magnetic["name"]})
    (args.out / "structures.json").write_text(json.dumps({"model": identity, "configurations": rows}, indent=2) + "\n")
    (args.out / "phonon-plan.json").write_text(json.dumps({"structures": phonon_plan}, indent=2) + "\n")
    return 0 if not args.relax or all(row["relaxed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())