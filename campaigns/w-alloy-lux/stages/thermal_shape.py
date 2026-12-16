#!/usr/bin/env python3
"""Sample finite-temperature stress and optimize cell shape at fixed volume using an MLIP."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

GPA_PER_EV_A3 = 160.2176634


def deviatoric(tensor):
    tensor = np.asarray(tensor, dtype=float)
    if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
        raise ValueError("stress must be a finite 3x3 tensor")
    symmetric = (tensor + tensor.T) / 2
    return symmetric - np.eye(3) * np.trace(symmetric) / 3


def strain_update(cell, stress_GPa, compliance_per_GPa, maximum_strain):
    if compliance_per_GPa <= 0 or maximum_strain <= 0:
        raise ValueError("shape compliance and strain cap must be positive")
    strain = -compliance_per_GPa * deviatoric(stress_GPa)
    magnitude = float(np.linalg.norm(strain))
    if magnitude > maximum_strain:
        strain *= maximum_strain / magnitude
    return np.asarray(cell) @ expm(strain)


def blocked_mean(values, blocks):
    values = np.asarray(values, dtype=float)
    if len(values) < blocks * 4 or blocks < 8 or not np.isfinite(values).all():
        raise ValueError("thermal shape sampling requires at least eight populated finite blocks")
    means = np.array([part.mean(axis=0) for part in np.array_split(values, blocks)])
    return values.mean(axis=0), means.std(axis=0, ddof=1) / np.sqrt(blocks)


def main():
    from ase import units
    from ase.constraints import FixCom
    from ase.io import read, write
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
    if not np.isfinite(plan["target_pressure_GPa"]):
        raise ValueError("target pressure must be finite")
    for key in ("timestep_fs", "friction_per_fs", "shape_compliance_per_GPa", "maximum_strain",
                "deviatoric_stress_tolerance_GPa", "mean_force_tolerance_eV_A", "maximum_rms_displacement_A"):
        if not np.isfinite(plan[key]) or plan[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("blocks", "sample_count", "sample_stride", "equilibration_steps", "shape_iterations", "replicas"):
        if isinstance(plan[key], bool) or not isinstance(plan[key], int) or plan[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if plan["blocks"] < 8 or plan["sample_count"] < plan["blocks"] * 4 or plan["replicas"] < 2:
        raise ValueError("at least two independent replicas and eight populated blocks are required")
    temperatures = plan["temperatures_K"]
    if not temperatures or len(set(temperatures)) != len(temperatures) or any(not np.isfinite(t) or t <= 0 for t in temperatures):
        raise ValueError("temperatures must be distinct, finite and positive")
    structure = (args.plan.parent / plan["structure"]).resolve()
    reference = read(structure)
    if not reference.pbc.all() or reference.constraints:
        raise ValueError("shape optimization requires an unconstrained periodic bulk reference")
    config = load_mlip_config(args.mlip_config)
    identity = model_hash(config)
    if identity["model_sha256"] != plan["model_sha256"]:
        raise ValueError("thermal shape model identity mismatch")
    if hashlib.sha256(structure.read_bytes()).hexdigest() != plan["structure_sha256"]:
        raise ValueError("thermal shape structure identity mismatch")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for temperature in temperatures:
        cell = reference.cell.array.copy()
        origin_volume = reference.get_volume()
        mean_positions = reference.get_scaled_positions(wrap=False)
        history = []
        converged = False
        for iteration in range(plan["shape_iterations"]):
            replica_stress, replica_force, displacements = [], [], []
            pooled_centers = []
            for replica in range(plan["replicas"]):
                atoms = reference.copy()
                atoms.set_cell(cell, scale_atoms=True)
                atoms.set_scaled_positions(mean_positions)
                atoms.set_constraint(FixCom())
                atoms.calc = make_mlip_calculator(config)
                rng = np.random.default_rng(plan["seed"] + replica + iteration * plan["replicas"])
                MaxwellBoltzmannDistribution(atoms, temperature_K=temperature, rng=rng)
                Stationary(atoms)
                dynamics = Langevin(atoms, plan["timestep_fs"] * units.fs, temperature_K=temperature,
                    friction=plan["friction_per_fs"] / units.fs, fixcm=False, rng=rng)
                dynamics.run(plan["equilibration_steps"])
                stresses, forces, scaled_displacements = [], [], []
                for _ in range(plan["sample_count"]):
                    dynamics.run(plan["sample_stride"])
                    stresses.append(atoms.get_stress(voigt=False, include_ideal_gas=True) * GPA_PER_EV_A3)
                    forces.append(atoms.get_forces(apply_constraint=False))
                    delta = atoms.get_scaled_positions(wrap=False) - mean_positions
                    delta -= np.round(delta)
                    scaled_displacements.append(delta)
                stress, stress_error = blocked_mean(stresses, plan["blocks"])
                force, force_error = blocked_mean(forces, plan["blocks"])
                replica_stress.append((stress, stress_error))
                replica_force.append((force, force_error))
                scaled_displacements = np.asarray(scaled_displacements)
                pooled_centers.append(scaled_displacements.mean(axis=0))
                displacements.append(float(np.sqrt(np.mean(np.sum((scaled_displacements @ cell) ** 2, axis=2)))))
            stress = np.mean([value[0] for value in replica_stress], axis=0)
            stress_error = np.maximum(np.max([value[1] for value in replica_stress], axis=0),
                                     np.std([value[0] for value in replica_stress], axis=0, ddof=1))
            force = np.mean([value[0] for value in replica_force], axis=0)
            force_error = np.maximum(np.max([value[1] for value in replica_force], axis=0),
                                    np.std([value[0] for value in replica_force], axis=0, ddof=1))
            stress_bound = float(np.max(abs(deviatoric(stress))) + 3 * np.max(stress_error))
            force_bound = float(np.max(np.linalg.norm(force, axis=1)) + 3 * np.max(np.linalg.norm(force_error, axis=1)))
            if max(displacements) > plan["maximum_rms_displacement_A"]:
                raise ValueError("thermal trajectory escaped its declared crystalline basin")
            history.append({"iteration": iteration, "stress_GPa": stress.tolist(),
                "stress_standard_error_GPa": stress_error.tolist(), "deviatoric_bound_GPa": stress_bound,
                "mean_force_bound_eV_A": force_bound, "cell_A": cell.tolist(), "rms_displacement_A": displacements})
            if (stress_bound <= plan["deviatoric_stress_tolerance_GPa"]
                    and force_bound <= plan["mean_force_tolerance_eV_A"]):
                converged = True
                break
            if iteration == plan["shape_iterations"] - 1:
                break
            mean_positions += np.mean(pooled_centers, axis=0)
            cell = strain_update(cell, stress, plan["shape_compliance_per_GPa"], plan["maximum_strain"])
            if not np.isclose(abs(np.linalg.det(cell)), origin_volume, rtol=1e-10):
                raise ValueError("shape update changed the prescribed volume")
        result_atoms = reference.copy()
        result_atoms.set_cell(cell, scale_atoms=True)
        result_atoms.set_scaled_positions(mean_positions)
        path = args.out / f"shape-{temperature:g}K.extxyz"
        write(path, result_atoms)
        rows.append({"temperature_K": temperature, "converged": converged,
            "structure": str(path.resolve()), "structure_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "history": history, "max_deviatoric_stress_GPa": history[-1]["deviatoric_bound_GPa"],
            "internal_coordinates_relaxed": history[-1]["mean_force_bound_eV_A"] <= plan["mean_force_tolerance_eV_A"]})
    valid = all(row["converged"] for row in rows) and plan.get("independent_md_convergence_established") is True
    result = {"schema": "studio.thermal_shape.v1", "converged": valid, "source": str(args.plan.resolve()),
        "model_sha256": identity["model_sha256"], "reference_structure_sha256": plan["structure_sha256"],
        "temperature_grid_K": temperatures, "volume_A3_per_atom": origin_volume / len(reference),
        "pressure_GPa": plan["target_pressure_GPa"],
        "max_deviatoric_stress_GPa": max(row["max_deviatoric_stress_GPa"] for row in rows),
        "internal_coordinates_relaxed": all(row["internal_coordinates_relaxed"] for row in rows), "rows": rows,
        "scope": "fixed-volume NVT shape stationarity; hydrostatic pressure selected later by F(V)+PV minimization",
        "limitations": ["Thermal mean positions are basin- and trajectory-dependent.",
                        "Independent timestep, block-length and system-size convergence remain required."]}
    (args.out / "shape-relaxation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())