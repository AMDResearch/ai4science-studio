#!/usr/bin/env python3
"""Continuous classical spin integration with a normalized dOmega/(4*pi) reference measure."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from anharmonic_integration import block_statistics, effective_samples

KB = 8.617333262145e-5


def energy(spins, pairs, anisotropy_eV):
    total = -sum(exchange * float(spins[first] @ spins[second]) for first, second, exchange in pairs)
    return total - float(anisotropy_eV * np.sum(spins[:, 2] ** 2))


def direction(rng):
    vector = rng.normal(size=3)
    return vector / np.linalg.norm(vector)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    for key in ("source", "structure_sha256", "energy_reference", "exchange_model_id"):
        if not plan.get(key):
            raise ValueError(f"spin model requires {key}")
    count, n_atoms = plan["n_spins"], plan["n_atoms"]
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in (count, n_atoms)) or count > n_atoms:
        raise ValueError("spin and atom counts must be positive integers, with n_spins <= n_atoms")
    pairs = plan["pairs"]
    seen = set()
    for first, second, exchange in pairs:
        if (not isinstance(first, int) or not isinstance(second, int) or not 0 <= first < second < count
                or (first, second) in seen or not math.isfinite(exchange)):
            raise ValueError("spin pairs must be unique ordered valid indices with finite exchange in eV")
        seen.add((first, second))
    anisotropy = float(plan["anisotropy_eV"])
    grid = np.asarray(plan["lambdas"], dtype=float)
    if (len(grid) < 5 or len(grid) % 2 != 1 or not np.isfinite(grid).all()
            or grid[0] != 0 or grid[-1] != 1 or np.any(np.diff(grid) <= 0)):
        raise ValueError("spin integration needs an odd lambda grid spanning [0,1]")
    for key in ("equilibration_sweeps", "sample_count", "blocks", "replicas"):
        if not isinstance(plan[key], int) or isinstance(plan[key], bool) or plan[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if plan["blocks"] < 8 or plan["sample_count"] < plan["blocks"] * 4 or plan["replicas"] < 2:
        raise ValueError("spin integration requires independent replicas and populated sampling blocks")
    for key in ("sampling_tolerance_eV_atom", "quadrature_tolerance_eV_atom", "minimum_effective_samples"):
        if not math.isfinite(plan[key]) or plan[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if not math.isfinite(anisotropy):
        raise ValueError("anisotropy must be finite")
    rows = []
    if not plan["temperatures_K"] or len(set(plan["temperatures_K"])) != len(plan["temperatures_K"]):
        raise ValueError("spin temperatures must be nonempty and distinct")
    for temperature in plan["temperatures_K"]:
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("spin temperatures must be positive")
        means, errors, windows = [], [], []
        for index, coupling in enumerate(grid):
            replicas = []
            for replica in range(plan["replicas"]):
                rng = np.random.default_rng(plan["seed"] + index * plan["replicas"] + replica)
                spins = np.array([direction(rng) for _ in range(count)])
                current = energy(spins, pairs, anisotropy)
                samples = []
                for sweep in range(plan["equilibration_sweeps"] + plan["sample_count"]):
                    for _ in range(count):
                        proposal = spins.copy()
                        proposal[int(rng.integers(count))] = direction(rng)
                        candidate = energy(proposal, pairs, anisotropy)
                        if math.log(max(float(rng.random()), np.finfo(float).tiny)) < -coupling * (candidate-current)/(KB*temperature):
                            spins, current = proposal, candidate
                    if sweep >= plan["equilibration_sweeps"]:
                        samples.append(current / n_atoms)
                mean, error = block_statistics(samples, plan["blocks"])
                replicas.append({"mean": mean, "error": error, "effective_samples": effective_samples(samples)})
            mean = float(np.mean([row["mean"] for row in replicas]))
            spread = max(row["mean"] for row in replicas) - min(row["mean"] for row in replicas)
            error = max(spread/2, max(row["error"] for row in replicas))
            means.append(mean)
            errors.append(error)
            windows.append({"lambda": float(coupling), "replicas": replicas})
        values = np.asarray(means)
        integral = float(np.sum(np.diff(grid)*(values[:-1]+values[1:])/2))
        coarse = float(np.sum(np.diff(grid[::2])*(values[::2][:-1]+values[::2][1:])/2))
        reference_energy = float(plan["reference_spin_energy_eV_atom"])
        degeneracy = float(plan["reference_state_measure"])
        if not math.isfinite(reference_energy) or not math.isfinite(degeneracy) or degeneracy <= 0:
            raise ValueError("spin reference energy and measure must be declared and finite")
        uncertainty = max(errors) + abs(integral-coarse)
        converged = (max(errors) <= plan["sampling_tolerance_eV_atom"]
                     and abs(integral-coarse) <= plan["quadrature_tolerance_eV_atom"]
                     and all(replica["effective_samples"] >= plan["minimum_effective_samples"]
                             for window in windows for replica in window["replicas"])
                     and plan.get("finite_size_converged") is True)
        rows.append({"temperature_K": temperature,
                     "delta_free_energy_eV_atom": integral - reference_energy - KB*temperature*count/n_atoms*math.log(degeneracy),
                     "uncertainty_eV_atom": uncertainty, "converged": converged,
                     "definition": "F_spin(T)-E_spin(reference)", "source": plan["source"],
                     "structure_sha256": plan["structure_sha256"], "energy_reference": plan["energy_reference"],
                     "exchange_model_id": plan["exchange_model_id"], "reference_spin_energy_eV_atom": reference_energy,
                     "measure": "independent unit vectors with normalized dOmega/(4*pi); explicit reference_state_measure",
                     "validity": plan.get("validity", {}),
                     "windows": windows})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows, "scope": "classical fixed-length spin Hamiltonian; no spin-lattice coupling or longitudinal fluctuations"}, indent=2, allow_nan=False)+"\n")
    return 0 if rows and all(row["converged"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())