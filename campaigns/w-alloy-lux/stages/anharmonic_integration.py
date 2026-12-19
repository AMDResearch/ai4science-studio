#!/usr/bin/env python3
"""Sample classical NVT coupling integration from a supplied harmonic Hessian to an MLIP."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def block_statistics(samples, blocks):
    values = np.asarray(samples, dtype=float)
    if not np.isfinite(values).all() or blocks < 4 or len(values) < blocks * 4:
        raise ValueError("at least four blocks with four finite samples per block are required")
    means = np.array([part.mean() for part in np.array_split(values, blocks)])
    return float(values.mean()), float(means.std(ddof=1) / np.sqrt(blocks))


def effective_samples(samples):
    values = np.asarray(samples, dtype=float)
    centered = values - values.mean()
    variance = float(centered @ centered)
    if variance == 0:
        return float(len(values))
    correlation_time = 1.0
    for lag in range(1, len(values) // 2):
        correlation = float(centered[:-lag] @ centered[lag:]) / variance
        if correlation <= 0:
            break
        correlation_time += 2 * correlation
    return len(values) / correlation_time


def main():
    from ase import units
    from ase.calculators.calculator import Calculator, all_changes
    from ase.constraints import FixCom
    from ase.geometry import find_mic
    from ase.io import read
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.backends.mlip.gate import model_hash

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--mlip-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    for key in ("temperature_K", "timestep_fs", "friction_per_fs", "sampling_tolerance_eV_atom",
                "block_error_tolerance_eV_atom", "quadrature_tolerance_eV_atom", "minimum_effective_samples",
                "maximum_reference_displacement_A"):
        if not np.isfinite(plan[key]) or plan[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("sample_count", "sample_stride", "equilibration_steps", "blocks"):
        if isinstance(plan[key], bool) or not isinstance(plan[key], int) or plan[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if plan["blocks"] < 8 or plan["sample_count"] < plan["blocks"] * 4:
        raise ValueError("at least eight blocks with four samples per block are required")
    structure = (args.plan.parent / plan["structure"]).resolve()
    hessian_path = (args.plan.parent / plan["hessian"]).resolve()
    reference = read(structure)
    data = np.load(hessian_path, allow_pickle=False)
    if plan.get("hessian_sha256") != hashlib.sha256(hessian_path.read_bytes()).hexdigest():
        raise ValueError("harmonic Hessian content hash mismatch")
    hessian = np.asarray(data["hessian_eV_A2"], dtype=float)
    if hessian.shape != (3 * len(reference), 3 * len(reference)) or not np.isfinite(hessian).all():
        raise ValueError("Hessian dimensions or units are invalid")
    if not np.allclose(hessian, hessian.T, atol=1e-8):
        raise ValueError("harmonic Hessian must be symmetric")
    translations = np.tile(np.eye(3), (len(reference), 1))
    if not np.allclose(hessian @ translations, 0, atol=1e-6):
        raise ValueError("harmonic Hessian must satisfy translational invariance")
    eigenvalues = np.linalg.eigvalsh(hessian)
    if np.count_nonzero(abs(eigenvalues) <= 1e-6) != 3 or eigenvalues.min() < -1e-6:
        raise ValueError("coupling integration requires a stable harmonic reference with three translations")
    config = load_mlip_config(args.mlip_config)
    identity = model_hash(config)
    if plan["model_sha256"] != identity["model_sha256"]:
        raise ValueError("Hessian and target MLIP must refer to the same declared model")
    if plan["structure_sha256"] != hashlib.sha256(structure.read_bytes()).hexdigest():
        raise ValueError("Hessian structure identity mismatch")
    target = make_mlip_calculator(config)
    reference.calc = target
    energy_zero = float(reference.get_potential_energy())
    if np.linalg.norm(reference.get_forces(), axis=1).max() > 0.01:
        raise ValueError("harmonic reference structure is not relaxed")

    class Coupled(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self, coupling):
            super().__init__()
            self.coupling = coupling
            self.delta = None

        def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            displacement = find_mic(atoms.positions - reference.positions, reference.cell, reference.pbc)[0]
            vector = displacement.ravel()
            harmonic_forces = -(hessian @ vector).reshape((-1, 3))
            harmonic_energy = energy_zero + 0.5 * vector @ hessian @ vector
            evaluated = atoms.copy()
            evaluated.calc = target
            energy, forces = evaluated.get_potential_energy(), evaluated.get_forces()
            self.delta = float(energy - harmonic_energy) / len(atoms)
            self.results = {"energy": (1 - self.coupling) * harmonic_energy + self.coupling * energy,
                            "forces": (1 - self.coupling) * harmonic_forces + self.coupling * forces}

    grid = np.asarray(plan["lambdas"], dtype=float)
    if len(grid) < 5 or len(grid) % 2 != 1 or grid[0] != 0 or grid[-1] != 1 or np.any(np.diff(grid) <= 0):
        raise ValueError("use an odd lambda grid of at least five points spanning [0, 1]")
    points = []
    args.out.mkdir(parents=True, exist_ok=True)
    from ase.io.trajectory import Trajectory
    for index, coupling in enumerate(grid):
        atoms = reference.copy()
        atoms.set_constraint([*atoms.constraints, FixCom()])
        atoms.calc = Coupled(coupling)
        rng = np.random.default_rng(plan["seed"] + index)
        MaxwellBoltzmannDistribution(atoms, temperature_K=plan["temperature_K"], rng=rng)
        Stationary(atoms)
        dynamics = Langevin(atoms, plan["timestep_fs"] * units.fs, temperature_K=plan["temperature_K"],
                            friction=plan["friction_per_fs"] / units.fs, rng=rng, fixcm=False)
        dynamics.run(plan["equilibration_steps"])
        samples = []
        trajectory_path = args.out / f"lambda-{index:03d}.traj"
        with Trajectory(trajectory_path, "w", atoms) as trajectory:
            for _ in range(plan["sample_count"]):
                dynamics.run(plan["sample_stride"])
                displacement = find_mic(atoms.positions - reference.positions, reference.cell, reference.pbc)[0]
                if np.linalg.norm(displacement, axis=1).max() > plan["maximum_reference_displacement_A"]:
                    raise ValueError("trajectory left its reference basin; reversible integration was not established")
                atoms.get_potential_energy()
                samples.append(atoms.calc.delta)
                trajectory.write(atoms)
        mean, error = block_statistics(samples, plan["blocks"])
        _, coarse_error = block_statistics(samples, plan["blocks"] // 2)
        stable_error = abs(error - coarse_error) <= plan["block_error_tolerance_eV_atom"]
        independent = effective_samples(samples)
        points.append({"lambda": float(coupling), "mean_delta_U_eV_atom": mean,
                       "standard_error_eV_atom": max(error, coarse_error),
                       "effective_samples": independent,
                       "converged": (stable_error and independent >= plan["minimum_effective_samples"]
                                     and max(error, coarse_error) <= plan["sampling_tolerance_eV_atom"]),
                       "source": str(trajectory_path.resolve()), "samples_eV_atom": samples})
    averages = np.array([point["mean_delta_U_eV_atom"] for point in points])
    integral = float(np.sum(np.diff(grid) * (averages[:-1] + averages[1:]) / 2))
    coarse = float(np.sum(np.diff(grid[::2]) * (averages[::2][:-1] + averages[::2][1:]) / 2))
    quadrature_error = abs(integral - coarse)
    weights = np.r_[np.diff(grid)[0] / 2, (np.diff(grid)[:-1] + np.diff(grid)[1:]) / 2, np.diff(grid)[-1] / 2]
    error = float(np.sqrt(sum((weight * point["standard_error_eV_atom"]) ** 2 for weight, point in zip(weights, points))))
    result = {"ensemble": "NVT", "reference": "classical_harmonic", "units": "eV/atom",
              "temperature_K": plan["temperature_K"], "model_sha256": identity["model_sha256"],
              "structure_sha256": plan["structure_sha256"], "points": points,
              "volume_A3_per_atom": float(reference.get_volume()) / len(reference),
              "quadrature_converged": quadrature_error <= plan["quadrature_tolerance_eV_atom"],
              "uncertainty_eV_atom": error + quadrature_error,
              "correction_eV_atom": integral, "source": str(args.plan.resolve()),
              "hessian_sha256": plan["hessian_sha256"],
              "limitations": ["Block agreement is a diagnostic, not proof of ergodicity.",
                              "Requires independent timestep, run-length and finite-size convergence studies.",
                              "Fixed magnetic inputs; no spin dynamics; classical anharmonic correction."]}
    result["converged"] = (all(point["converged"] for point in points) and result["quadrature_converged"]
                           and plan.get("independent_md_convergence_established") is True)
    (args.out / "anharmonic.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if result["converged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())