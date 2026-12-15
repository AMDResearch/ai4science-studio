#!/usr/bin/env python3
"""Reduce explicit finite-temperature phase evidence without filling missing terms with zero."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

KB = 8.617333262145e-5


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def require_evidence(record, label):
    if record.get("converged") is not True or not record.get("source"):
        raise ValueError(f"{label} requires a converged result and source provenance")
    return record


def coupling_integral(record):
    require_evidence(record, "anharmonic integration")
    if record.get("ensemble") != "NVT" or record.get("reference") != "classical_harmonic":
        raise ValueError("anharmonic integration must use an NVT classical-harmonic reference")
    if record.get("units") != "eV/atom":
        raise ValueError("coupling integrands must be in eV/atom")
    points = record.get("points", [])
    if len(points) < 3:
        raise ValueError("coupling integration requires at least three lambda windows")
    coordinates, averages = [], []
    for point in points:
        require_evidence(point, "lambda window")
        coordinates.append(finite(point["lambda"], "lambda"))
        averages.append(finite(point["mean_delta_U_eV_atom"], "mean delta U"))
        if finite(point["effective_samples"], "effective samples") < 2:
            raise ValueError("lambda windows require decorrelated effective sample counts")
        if finite(point["standard_error_eV_atom"], "standard error") < 0:
            raise ValueError("standard error cannot be negative")
    if coordinates[0] != 0 or coordinates[-1] != 1 or any(
        right <= left for left, right in zip(coordinates, coordinates[1:])
    ):
        raise ValueError("lambda grid must increase strictly from zero to one")
    if record.get("quadrature_converged") is not True:
        raise ValueError("lambda-grid quadrature convergence must be established separately")
    uncertainty = finite(record["uncertainty_eV_atom"], "integration uncertainty")
    if uncertainty < 0:
        raise ValueError("integration uncertainty cannot be negative")
    integral = float(np.sum(np.diff(coordinates) * (np.array(averages[:-1]) + averages[1:]) / 2))
    return integral, uncertainty


def partition(states, temperature, n_atoms):
    """Absolute finite-cell partition sum; sampled configurations do not determine degeneracy."""
    if not states:
        raise ValueError("ensemble has no states")
    energies, logs = [], []
    for state in states:
        degeneracy = state["degeneracy"]
        if isinstance(degeneracy, bool) or not isinstance(degeneracy, int) or degeneracy < 1:
            raise ValueError("state degeneracy must be a positive integer")
        energies.append(finite(state["free_energy_eV_atom"], "microstate free energy"))
        logs.append(math.log(degeneracy))
    minimum = min(energies)
    exponents = np.asarray(logs) - n_atoms * (np.asarray(energies) - minimum) / (KB * temperature)
    maximum = float(exponents.max())
    return minimum - KB * temperature / n_atoms * (maximum + math.log(float(np.exp(exponents - maximum).sum())))


def reduce_phase(phase, temperatures, model, reference):
    if phase.get("model_sha256") != model or phase.get("energy_reference") != reference:
        raise ValueError("all phases must use the same model and energy reference")
    n_atoms = phase["n_atoms"]
    if isinstance(n_atoms, bool) or not isinstance(n_atoms, int) or n_atoms < 1:
        raise ValueError("n_atoms must be a positive integer")
    volume = finite(phase["volume_A3_per_atom"], "volume per atom")
    if volume <= 0:
        raise ValueError("volume must be positive")
    if phase.get("ensemble_complete") is not True or not phase.get("ensemble_basis"):
        raise ValueError("a representative subset is not an absolute partition function; supply a complete declared ensemble")
    configurations = phase.get("configurations", [])
    if not configurations:
        raise ValueError("phase requires configurations")
    rows = []
    for temperature in temperatures:
        ordering_states, uncertainty_bounds = [], []
        for configuration in configurations:
            if configuration.get("relaxed") is not True or not configuration.get("structure_sha256"):
                raise ValueError("configuration requires relaxed structure provenance")
            magnetic_states = configuration.get("magnetic_states", [])
            if not magnetic_states or configuration.get("magnetic_ensemble_complete") is not True:
                raise ValueError("magnetic ensemble cannot be omitted, including for nonmagnetic phases")
            magnetic_rows, magnetic_uncertainties = [], []
            for state in magnetic_states:
                if not state.get("magnetic_state"):
                    raise ValueError("every magnetic microstate needs an explicit label")
                samples = state.get("temperatures", [])
                matching = [sample for sample in samples if sample.get("temperature_K") == temperature]
                if len(matching) != 1:
                    raise ValueError(f"exactly one sample required at {temperature} K for every microstate")
                sample = require_evidence(matching[0], "temperature sample")
                if (sample.get("model_sha256") != model
                        or sample.get("structure_sha256") != configuration["structure_sha256"]
                        or sample.get("magnetic_state") != state["magnetic_state"]
                        or sample.get("volume_A3_per_atom") != volume):
                    raise ValueError("temperature sample model, structure, magnetic state or volume mismatch")
                electronic = require_evidence(sample["electronic"], "electronic correction")
                if (electronic.get("structure_sha256") != configuration["structure_sha256"]
                        or electronic.get("energy_reference") != reference
                        or electronic.get("temperature_K") != temperature):
                    raise ValueError("electronic evidence reference, structure or temperature mismatch")
                if electronic.get("definition") != "F_el(T)-F_el(0)":
                    raise ValueError("electronic correction must subtract its zero-temperature baseline")
                correction = finite(electronic["delta_free_energy_eV_atom"], "electronic correction")
                uncertainty = finite(electronic["uncertainty_eV_atom"], "electronic uncertainty")
                if uncertainty < 0:
                    raise ValueError("electronic uncertainty cannot be negative")
                reference_kind = sample["reference_kind"]
                if reference_kind == "stable_harmonic":
                    phonons = require_evidence(sample["phonons"], "phonon reference")
                    if phonons.get("dynamically_stable") is not True or phonons.get("numerically_converged") is not True:
                        raise ValueError("harmonic reference must be stable and numerically converged")
                    if (phonons.get("model_sha256") != model
                            or phonons.get("structure_sha256") != configuration["structure_sha256"]
                            or phonons.get("temperature_K") != temperature):
                        raise ValueError("phonon reference identity mismatch")
                    static = finite(state["static_energy_eV_atom"], "static energy")
                    harmonic = finite(phonons["quantum_free_energy_eV_atom"], "quantum harmonic free energy")
                    integration = sample["anharmonic"]
                    if (integration.get("model_sha256") != model
                            or integration.get("structure_sha256") != configuration["structure_sha256"]
                            or integration.get("temperature_K") != temperature
                            or integration.get("volume_A3_per_atom") != volume):
                        raise ValueError("anharmonic reference identity mismatch")
                    anharmonic, anharmonic_uncertainty = coupling_integral(integration)
                    total = static + harmonic + anharmonic + correction
                    uncertainty += anharmonic_uncertainty
                elif reference_kind == "finite_temperature_absolute":
                    absolute = require_evidence(sample["absolute_free_energy"], "finite-temperature reference")
                    if absolute.get("contains") != ["static", "vibrational", "anharmonic"]:
                        raise ValueError("absolute reference must include static, vibrational and anharmonic terms only")
                    if absolute.get("normalization_established") is not True:
                        raise ValueError("a temperature-dependent effective phonon spectrum alone is not an absolute free energy")
                    if (absolute.get("model_sha256") != model
                            or absolute.get("structure_sha256") != configuration["structure_sha256"]
                            or absolute.get("temperature_K") != temperature):
                        raise ValueError("absolute free-energy reference identity mismatch")
                    total = finite(absolute["free_energy_eV_atom"], "absolute free energy") + correction
                    uncertainty += finite(absolute["uncertainty_eV_atom"], "absolute uncertainty")
                else:
                    raise ValueError(f"unknown free-energy reference {reference_kind}")
                if uncertainty < 0:
                    raise ValueError("uncertainty cannot be negative")
                magnetic_rows.append({"free_energy_eV_atom": total, "degeneracy": state["degeneracy"]})
                magnetic_uncertainties.append(uncertainty)
            ordering_states.append({"free_energy_eV_atom": partition(magnetic_rows, temperature, n_atoms),
                                    "degeneracy": configuration["degeneracy"]})
            uncertainty_bounds.append(max(magnetic_uncertainties))
        rows.append({"phase_id": phase["phase_id"], "formula": phase["formula"],
                     "method_signature": f"{model}:{reference}:finite-cell-ensemble",
                     "temperature_K": temperature, "temperature_sampled": True, "n_atoms": n_atoms,
                     "static_energy_eV_per_atom": 0.0,
                     "configurational_free_energy_eV_per_atom": partition(ordering_states, temperature, n_atoms),
                     "free_energy_method": "caller_supplied",
                     "free_energy_uncertainty_eV_per_atom": max(uncertainty_bounds)})
    return rows


def assemble(plan):
    temperatures = [finite(value, "temperature") for value in plan["temperatures_K"]]
    if not temperatures or len(set(temperatures)) != len(temperatures) or any(value <= 0 for value in temperatures):
        raise ValueError("temperatures must be distinct and positive")
    model, reference = plan["model_sha256"], plan["energy_reference"]
    if not model or not reference:
        raise ValueError("model and energy reference must be explicit")
    entries, names = [], set()
    for phase in plan["phases"]:
        if phase["phase_id"] in names:
            raise ValueError("duplicate phase id")
        names.add(phase["phase_id"])
        entries.extend(reduce_phase(phase, temperatures, model, reference))
    if not entries:
        raise ValueError("no complete phase evidence")
    return {"schema": "matsim_agents.finite_temperature_bundle.v1", "temperatures_K": temperatures,
            "target_formula": plan["target_formula"], "entries": entries,
            "notes": {"scope": "fixed-volume finite-cell ensemble; not a thermodynamic-limit or constant-pressure result",
                      "anharmonic_approximation": "classical thermodynamic integration plus quantum harmonic baseline",
                      "missing_phases_are_not_inferred": True}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    raw = args.evidence.read_bytes()
    bundle = assemble(json.loads(raw))
    bundle["notes"]["evidence_sha256"] = hashlib.sha256(raw).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n")
    if args.report:
        from matsim_agents.science.thermodynamics.finite_temperature import FiniteTemperatureEntry, finite_temperature_hull
        entries = [FiniteTemperatureEntry(**entry) for entry in bundle["entries"]]
        hull = finite_temperature_hull(entries, bundle["temperatures_K"], bundle["target_formula"])
        report = {"schema": "studio.phase_free_energy_report.v1", "hull": hull.model_dump(mode="json"),
                  "entries": bundle["entries"], "assumptions": bundle["notes"],
                  "scope": "finite-cell fixed-volume Helmholtz hull, not a constant-pressure phase diagram"}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())