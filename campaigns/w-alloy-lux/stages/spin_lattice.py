#!/usr/bin/env python3
"""Joint atomic and variable-length spin integration for a supplied, calibrated spin-lattice Hamiltonian."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from absolute_reference import einstein_free_energy
from anharmonic_integration import block_statistics, effective_samples

KB = 8.617333262145e-5


def magnetic_energy(positions, moments, cell, model):
    from ase.geometry import find_mic
    positions, moments = np.asarray(positions), np.asarray(moments)
    total = 0.0
    for index, coefficients in enumerate(model["onsite"]):
        squared = float(moments[index] @ moments[index])
        total += coefficients["a2_eV_muB2"] * squared + coefficients["a4_eV_muB4"] * squared ** 2
    for pair in model["pairs"]:
        first, second = pair["sites"]
        vector = find_mic(positions[second] - positions[first], cell, True)[0]
        distance = float(np.linalg.norm(vector))
        exchange = pair["J0_eV_muB2"] + pair["dJ_dr_eV_muB2_A"] * (distance - pair["reference_distance_A"])
        total -= exchange * float(moments[first] @ moments[second])
    return float(total)


def uniform_ball(rng, radius):
    vector = rng.normal(size=3)
    return vector / np.linalg.norm(vector) * radius * float(rng.random()) ** (1 / 3)


def validate_hamiltonian(model, n_atoms):
    if model.get("energy_definition") != "E_total=E_base_spin_independent+E_magnetic":
        raise ValueError("spin-lattice model must declare its non-double-counting energy definition")
    if model.get("base_spin_independent") is not True:
        raise ValueError("joint spin integration requires a calibrated spin-independent base potential")
    if not model.get("calibration_source") or not model.get("validation_source"):
        raise ValueError("spin-lattice parameters require distinct calibration and validation provenance")
    if model["calibration_source"] == model["validation_source"]:
        raise ValueError("calibration and validation data must be independent")
    if len(model["onsite"]) != n_atoms:
        raise ValueError("onsite coefficients must be declared for every atom")
    for onsite in model["onsite"]:
        if not all(math.isfinite(onsite[key]) for key in ("a2_eV_muB2", "a4_eV_muB4")):
            raise ValueError("onsite coefficients must be finite")
        if onsite["a4_eV_muB4"] < 0:
            raise ValueError("negative quartic coefficient is not supported")
    seen = set()
    for pair in model["pairs"]:
        first, second = pair["sites"]
        if (any(isinstance(value, bool) or not isinstance(value, int) for value in (first, second))
            or not 0 <= first < second < n_atoms or (first, second) in seen):
            raise ValueError("exchange pairs require unique ordered site indices")
        seen.add((first, second))
        if not all(math.isfinite(pair[key]) for key in ("J0_eV_muB2", "dJ_dr_eV_muB2_A", "reference_distance_A")):
            raise ValueError("exchange coefficients must be finite")
        if pair["reference_distance_A"] <= 0:
            raise ValueError("reference exchange distance must be positive")
    if not model.get("validity") or model["validity"].get("converged") is not True:
        raise ValueError("spin-lattice Hamiltonian requires validation evidence")
    validity = model["validity"]
    domain = validity.get("temperature_range_K", [])
    if (not validity.get("source") or len(domain) != 2
            or not all(math.isfinite(value) for value in domain) or not 0 < domain[0] <= domain[1]
            or not math.isfinite(validity.get("maximum_moment_muB", float("nan")))
            or validity["maximum_moment_muB"] <= 0):
        raise ValueError("Hamiltonian validation requires a finite temperature and moment domain")


def main():
    from ase.io import read
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.backends.mlip.gate import model_hash

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--mlip-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    path = (args.plan.parent / plan["structure"]).resolve()
    atoms = read(path)
    model = plan["hamiltonian"]
    validate_hamiltonian(model, len(atoms))
    if not atoms.pbc.all() or atoms.constraints:
        raise ValueError("spin-lattice integration requires unconstrained periodic structures")
    positions, cell = atoms.positions.copy(), atoms.cell.array.copy()
    temperature, spring, bound, step, radius = [float(plan[key]) for key in (
        "temperature_K", "spring_eV_A2", "basin_halfwidth_A", "proposal_step_A", "maximum_moment_muB")]
    if not all(math.isfinite(value) and value > 0 for value in (temperature, spring, bound, step, radius)):
        raise ValueError("temperature, reference and sampling controls must be positive")
    if step > bound:
        raise ValueError("atomic proposal step exceeds the reference basin")
    if not np.allclose(cell, np.diag(np.diag(cell))) or bound >= min(np.diag(cell)) / 2:
        raise ValueError("current labelled basin requires an orthorhombic cell with nonwrapping bounds")
    if (not model["validity"]["temperature_range_K"][0] <= temperature <= model["validity"]["temperature_range_K"][1]
            or radius > model["validity"]["maximum_moment_muB"]):
        raise ValueError("spin integration exceeds the calibrated Hamiltonian domain")
    config = load_mlip_config(args.mlip_config)
    identity = model_hash(config)
    if identity["model_sha256"] != plan["model_sha256"]:
        raise ValueError("base-potential identity mismatch")
    if hashlib.sha256(path.read_bytes()).hexdigest() != plan["structure_sha256"]:
        raise ValueError("reference structure identity mismatch")
    atoms.calc = make_mlip_calculator(config)
    offset = float(atoms.get_potential_energy())
    grid = np.asarray(plan["lambdas"], dtype=float)
    if (len(grid) < 5 or len(grid) % 2 != 1 or not np.isfinite(grid).all()
            or grid[0] != 0 or grid[-1] != 1 or np.any(np.diff(grid) <= 0)):
        raise ValueError("use an odd increasing lambda grid spanning [0,1]")
    for key in ("replicas", "blocks", "sample_count", "equilibration_sweeps"):
        if isinstance(plan[key], bool) or not isinstance(plan[key], int) or plan[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if plan["replicas"] < 2 or plan["blocks"] < 8 or plan["sample_count"] < plan["blocks"] * 4:
        raise ValueError("joint integration requires independent replicas and populated blocks")
    for key in ("sampling_tolerance_eV_atom", "quadrature_tolerance_eV_atom", "minimum_effective_samples",
                "maximum_boundary_probability"):
        if not math.isfinite(plan[key]) or plan[key] <= 0:
            raise ValueError(f"invalid {key}")
    points, edge_probabilities = [], []
    args.out.mkdir(parents=True, exist_ok=True)
    for index, coupling in enumerate(grid):
        replicas = []
        for replica in range(plan["replicas"]):
            rng = np.random.default_rng(plan["seed"] + index * plan["replicas"] + replica)
            displacement = np.zeros_like(positions)
            moments = np.array([uniform_ball(rng, radius) for _ in atoms])
            def evaluate(delta, spins):
                atoms.positions = positions + delta
                target = float(atoms.get_potential_energy()) + magnetic_energy(atoms.positions, spins, cell, model)
                reference = offset + spring * float(np.sum(delta ** 2)) / 2
                return target, reference, coupling * target + (1-coupling) * reference
            target, reference, current = evaluate(displacement, moments)
            samples, edges = [], []
            for sweep in range(plan["equilibration_sweeps"] + plan["sample_count"]):
                for _ in range(2 * len(atoms)):
                    delta, spins = displacement.copy(), moments.copy()
                    selected = int(rng.integers(len(atoms)))
                    if rng.random() < 0.5:
                        delta[selected] += rng.uniform(-step, step, 3)
                        if np.any(abs(delta[selected]) >= bound):
                            continue
                    else:
                        spins[selected] = uniform_ball(rng, radius)
                    proposed_target, proposed_reference, proposed = evaluate(delta, spins)
                    if math.log(max(float(rng.random()), np.finfo(float).tiny)) < -(proposed-current)/(KB*temperature):
                        displacement, moments, target, reference, current = delta, spins, proposed_target, proposed_reference, proposed
                if sweep >= plan["equilibration_sweeps"]:
                    samples.append((target-reference)/len(atoms))
                    edges.append(bool(np.any(abs(displacement) > 0.9*bound)
                                      or np.any(np.linalg.norm(moments, axis=1) > 0.9*radius)))
            mean, error = block_statistics(samples, plan["blocks"])
            replicas.append({"mean": mean, "error": error, "effective_samples": effective_samples(samples),
                             "boundary_probability": float(np.mean(edges))})
            (args.out / f"lambda-{index}-replica-{replica}.json").write_text(json.dumps({
                "samples_delta_U_eV_atom": samples, "statistics": replicas[-1]}, indent=2)+"\n")
        means = [row["mean"] for row in replicas]
        points.append({"lambda": float(coupling), "mean": float(np.mean(means)),
                       "error": max(max(row["error"] for row in replicas), (max(means)-min(means))/2),
                       "effective_samples": min(row["effective_samples"] for row in replicas)})
        edge_probabilities.append(max(row["boundary_probability"] for row in replicas))
    values = np.array([point["mean"] for point in points])
    integral = float(np.sum(np.diff(grid)*(values[:-1]+values[1:])/2))
    coarse = float(np.sum(np.diff(grid[::2])*(values[::2][:-1]+values[::2][1:])/2))
    quadrature = abs(integral-coarse)
    reference_free = einstein_free_energy(atoms.get_masses(),temperature,spring,bound,offset)
    converged = (max(point["error"] for point in points) <= plan["sampling_tolerance_eV_atom"]
        and quadrature <= plan["quadrature_tolerance_eV_atom"]
        and all(point["effective_samples"] >= plan["minimum_effective_samples"] for point in points)
        and edge_probabilities[-1] <= plan["maximum_boundary_probability"]
        and plan.get("independent_size_sampling_convergence") is True)
    result = {"schema": "studio.spin_lattice.v1", "converged": converged, "normalization_established": True,
        "source": str(args.plan.resolve()), "reference": "bounded_labelled_Einstein_uniform_spin_ball",
        "model_sha256": identity["model_sha256"], "hamiltonian_sha256": hashlib.sha256(json.dumps(model,sort_keys=True).encode()).hexdigest(),
        "calibration_source": model["calibration_source"], "validation_source": model["validation_source"],
        "hamiltonian_validity": model["validity"],
        "structure_sha256": plan["structure_sha256"], "temperature_K": temperature,
        "volume_A3_per_atom": atoms.get_volume()/len(atoms), "quantum_statistics": "classical",
        "free_energy_eV_atom": reference_free+integral,
        "uncertainty_eV_atom": max(point["error"] for point in points)+quadrature,
        "contains": ["static", "vibrational", "anharmonic", "magnetic"],
        "spin_measure": "product of d^3m/(4*pi*m_max^3/3) inside the declared moment ball",
        "reference_basin_halfwidth_A": bound, "maximum_moment_muB": radius,
        "target_boundary_probability": edge_probabilities[-1], "points": points,
        "limitations": ["Hamiltonian and measure require physical calibration; bounds require convergence studies.",
                        "Labelled crystalline basin, no particle permutations inferred."]}
    (args.out / "spin-lattice-free-energy.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return 0 if converged else 1


if __name__ == "__main__":
    raise SystemExit(main())