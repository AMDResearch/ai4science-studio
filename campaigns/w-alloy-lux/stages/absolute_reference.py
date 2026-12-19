#!/usr/bin/env python3
"""Absolute classical free energy of a declared labelled crystal basin via bounded Einstein integration."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, atomic_mass, electron_volt, h

from anharmonic_integration import block_statistics, effective_samples

KB = Boltzmann / electron_volt


def einstein_free_energy(masses_amu, temperature, spring_eV_A2, bound_A, energy_offset_eV=0):
    masses = np.asarray(masses_amu, dtype=float)
    if (masses.ndim != 1 or not len(masses) or not np.isfinite(masses).all() or np.any(masses <= 0)
            or not all(math.isfinite(value) and value > 0 for value in (temperature, spring_eV_A2, bound_A))):
        raise ValueError("Einstein reference requires positive masses, temperature, spring and basin bounds")
    kt = KB * temperature
    integral_A = math.sqrt(2 * math.pi * kt / spring_eV_A2) * math.erf(bound_A * math.sqrt(spring_eV_A2 / (2 * kt)))
    wavelength_A = h / np.sqrt(2 * math.pi * masses * atomic_mass * Boltzmann * temperature) / 1e-10
    log_partition = float(np.sum(3 * np.log(integral_A / wavelength_A)))
    return (float(energy_offset_eV) - kt * log_partition) / len(masses)


def main():
    from ase.io import read
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.backends.mlip.gate import model_hash
    from phase_free_energy import coupling_integral

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--mlip-config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    structure = (args.plan.parent / plan["structure"]).resolve()
    atoms = read(structure)
    if not atoms.pbc.all() or atoms.constraints:
        raise ValueError("reference requires unconstrained fully periodic structures")
    cell = np.asarray(atoms.cell)
    if not np.allclose(cell, np.diag(np.diag(cell))) or np.any(np.diag(cell) <= 0):
        raise ValueError("bounded reference currently requires a positive orthorhombic cell")
    temperature = float(plan["temperature_K"])
    spring, bound, step = (float(plan[key]) for key in ("spring_eV_A2", "basin_halfwidth_A", "proposal_step_A"))
    if not all(math.isfinite(value) and value > 0 for value in (temperature, spring, bound, step)):
        raise ValueError("reference and proposal settings must be finite and positive")
    if bound >= np.min(np.diag(cell)) / 2 or step > bound:
        raise ValueError("basin must not span periodic images and proposal step must fit in the basin")
    for key in ("equilibration_sweeps", "sample_sweeps", "sample_stride", "blocks", "replicas"):
        if isinstance(plan[key], bool) or not isinstance(plan[key], int) or plan[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if plan["replicas"] < 2 or plan["blocks"] < 8 or plan["sample_sweeps"] < plan["blocks"] * 4 * plan["sample_stride"]:
        raise ValueError("independent replicas and sufficiently populated blocks are required")
    if not plan.get("energy_reference") or not plan.get("magnetic_state"):
        raise ValueError("energy reference and magnetic state must be declared")
    config = load_mlip_config(args.mlip_config)
    identity = model_hash(config)
    structure_hash = hashlib.sha256(structure.read_bytes()).hexdigest()
    if identity["model_sha256"] != plan["model_sha256"] or structure_hash != plan["structure_sha256"]:
        raise ValueError("model or reference structure identity mismatch")
    calculator = make_mlip_calculator(config)
    positions = atoms.positions.copy()
    atoms.calc = calculator
    offset = float(atoms.get_potential_energy())
    reference_free = einstein_free_energy(atoms.get_masses(), temperature, spring, bound, offset)
    grid = np.asarray(plan["lambdas"], dtype=float)
    if (len(grid) < 5 or len(grid) % 2 != 1 or not np.isfinite(grid).all()
            or grid[0] != 0 or grid[-1] != 1 or np.any(np.diff(grid) <= 0)):
        raise ValueError("lambda grid must have an odd number of at least five increasing points spanning [0,1]")
    for key in ("sampling_tolerance_eV_atom", "replica_tolerance_eV_atom", "quadrature_tolerance_eV_atom",
                "minimum_effective_samples", "maximum_boundary_probability"):
        if not math.isfinite(plan[key]) or plan[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    args.out.mkdir(parents=True, exist_ok=True)
    points, replica_records, boundary_probabilities = [], [], []
    for index, coupling in enumerate(grid):
        replicas = []
        for replica in range(plan["replicas"]):
            rng = np.random.default_rng(plan["seed"] + index * plan["replicas"] + replica)
            displacement = rng.uniform(-min(step, bound), min(step, bound), size=(len(atoms), 3))
            def evaluate(value):
                atoms.positions = positions + value
                return float(atoms.get_potential_energy()), float(offset + spring * np.sum(value * value) / 2)
            target, harmonic = evaluate(displacement)
            coupled = coupling * target + (1 - coupling) * harmonic
            samples, edge = [], []
            for sweep in range(plan["equilibration_sweeps"] + plan["sample_sweeps"]):
                for _ in range(len(atoms)):
                    proposal = displacement.copy()
                    atom = int(rng.integers(len(atoms)))
                    proposal[atom] += rng.uniform(-step, step, 3)
                    if np.any(abs(proposal[atom]) >= bound):
                        continue
                    proposed_target, proposed_harmonic = evaluate(proposal)
                    proposed = coupling * proposed_target + (1 - coupling) * proposed_harmonic
                    if math.log(max(float(rng.random()), np.finfo(float).tiny)) < -(proposed - coupled) / (KB * temperature):
                        displacement, target, harmonic, coupled = proposal, proposed_target, proposed_harmonic, proposed
                if sweep >= plan["equilibration_sweeps"] and (sweep - plan["equilibration_sweeps"]) % plan["sample_stride"] == 0:
                    samples.append((target - harmonic) / len(atoms))
                    edge.append(bool(np.any(abs(displacement) > 0.9 * bound)))
            mean, error = block_statistics(samples, plan["blocks"])
            independent = effective_samples(samples)
            replicas.append({"mean": mean, "error": error, "effective_samples": independent,
                             "boundary_probability": float(np.mean(edge))})
            path = args.out / f"lambda-{index:03d}-replica-{replica:03d}.json"
            path.write_text(json.dumps({"delta_U_eV_atom": samples, "statistics": replicas[-1]}, indent=2) + "\n")
        spread = max(row["mean"] for row in replicas) - min(row["mean"] for row in replicas)
        mean = float(np.mean([row["mean"] for row in replicas]))
        error = max(max(row["error"] for row in replicas), spread / 2)
        good = (error <= plan["sampling_tolerance_eV_atom"] and spread <= plan["replica_tolerance_eV_atom"]
                and all(row["effective_samples"] >= plan["minimum_effective_samples"] for row in replicas))
        points.append({"lambda": float(coupling), "mean_delta_U_eV_atom": mean,
                       "standard_error_eV_atom": error, "effective_samples": min(row["effective_samples"] for row in replicas),
                       "converged": good, "source": str(args.out.resolve())})
        replica_records.append(replicas)
        boundary_probabilities.append(max(row["boundary_probability"] for row in replicas))
    averages = np.array([point["mean_delta_U_eV_atom"] for point in points])
    integral = float(np.sum(np.diff(grid) * (averages[:-1] + averages[1:]) / 2))
    coarse = float(np.sum(np.diff(grid[::2]) * (averages[::2][:-1] + averages[::2][1:]) / 2))
    error = abs(integral - coarse) + max(point["standard_error_eV_atom"] for point in points)
    quadrature_ok = abs(integral - coarse) <= plan["quadrature_tolerance_eV_atom"]
    boundary_ok = boundary_probabilities[-1] <= plan["maximum_boundary_probability"]
    converged = all(point["converged"] for point in points) and quadrature_ok and boundary_ok
    result = {"schema": "studio.absolute_reference.v1", "reference": "bounded_labelled_Einstein",
              "temperature_K": temperature, "volume_A3_per_atom": atoms.get_volume() / len(atoms),
              "model_sha256": identity["model_sha256"], "structure_sha256": structure_hash,
              "energy_reference": plan["energy_reference"], "magnetic_state": plan["magnetic_state"],
              "free_energy_eV_atom": reference_free + integral, "uncertainty_eV_atom": error,
              "reference_free_energy_eV_atom": reference_free, "integration_correction_eV_atom": integral,
              "converged": converged, "normalization_established": True,
              "contains": ["static", "vibrational", "anharmonic"], "quantum_statistics": "classical",
              "assignment_normalization": "one labelled assignment basin; no permutation or basin multiplicity inferred",
              "reference_basin_halfwidth_A": bound, "target_boundary_probability": boundary_probabilities[-1],
              "source": str(args.plan.resolve()), "points": points, "replicas": replica_records,
              "scope": "absolute classical free energy of a bounded labelled basin, not an unrestricted phase"}
    (args.out / "absolute-free-energy.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if converged else 1


if __name__ == "__main__":
    raise SystemExit(main())