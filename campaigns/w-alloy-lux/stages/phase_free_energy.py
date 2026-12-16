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
GPA_PER_EV_A3 = 160.2176634


def assess_convergence(studies):
    required = {"system_size", "sampling_length", "independent_replicas", "coupling_grid"}
    if set(studies) != required:
        raise ValueError(f"convergence assessment requires {sorted(required)}")
    result = {}
    for name, study in studies.items():
        require_evidence(study, f"{name} evidence")
        values = [finite(value, name) for value in study["free_energy_eV_atom"]]
        controls = study["controls"]
        if len(values) < 2 or len(controls) != len(values) or len({json.dumps(value, sort_keys=True) for value in controls}) != len(controls):
            raise ValueError(f"{name} needs distinct matched controls and results")
        tolerance = finite(study["tolerance_eV_atom"], "convergence tolerance")
        if tolerance <= 0:
            raise ValueError("convergence tolerance must be positive")
        difference = max(values) - min(values)
        result[name] = {"passed": difference <= tolerance, "spread_eV_atom": difference,
                        "tolerance_eV_atom": tolerance, "source": study["source"]}
    return result


def hull_uncertainty(entries, temperatures, target, settings):
    from matsim_agents.science.thermodynamics.finite_temperature import finite_temperature_hull
    from pymatgen.core import Composition
    target_composition = Composition(target).fractional_composition
    phase_id = settings["target_phase_id"]
    if not any(entry.phase_id == phase_id for entry in entries):
        raise ValueError("uncertainty target phase is absent")
    samples = settings["samples"]
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 100:
        raise ValueError("hull uncertainty requires at least 100 samples")
    covariance = np.asarray(settings["covariance_eV2_atom2"], dtype=float)
    if covariance.shape != (len(entries), len(entries)) or not np.isfinite(covariance).all():
        raise ValueError("covariance dimensions must match the ordered bundle entries")
    if settings["entry_order"] != [[entry.phase_id, entry.temperature_K] for entry in entries]:
        raise ValueError("covariance entry order mismatch")
    if not settings.get("source") or not settings.get("covariance_basis"):
        raise ValueError("uncertainty requires a source and declared covariance basis")
    if not np.allclose(covariance, covariance.T, atol=1e-14) or np.linalg.eigvalsh(covariance).min() < -1e-12:
        raise ValueError("covariance must be symmetric positive semidefinite")
    for index, entry in enumerate(entries):
        declared = entry.free_energy_uncertainty_eV_per_atom
        if declared is None or covariance[index, index] + 1e-15 < declared ** 2:
            raise ValueError("covariance understates the declared entry uncertainty")
    tolerance = finite(settings["stability_tolerance_eV_atom"], "stability tolerance")
    if tolerance < 0:
        raise ValueError("stability tolerance cannot be negative")
    rng = np.random.default_rng(settings["seed"])
    values = {temperature: [] for temperature in temperatures}
    decompositions = {temperature: {} for temperature in temperatures}
    for perturbation in rng.multivariate_normal(np.zeros(len(entries)), covariance, size=samples):
        perturbed = [entry.model_copy(update={"configurational_free_energy_eV_per_atom":
            entry.configurational_free_energy_eV_per_atom + float(delta)}) for entry, delta in zip(entries, perturbation)]
        hull = finite_temperature_hull(perturbed, temperatures, target)
        for point in hull.points:
            candidates = [entry for entry in perturbed if entry.temperature_K == point.temperature_K
                          and Composition(entry.formula).fractional_composition == target_composition]
            selected = [entry for entry in candidates if entry.phase_id == phase_id]
            if len(selected) != 1:
                raise ValueError("uncertainty target requires exactly one matching phase per temperature")
            minimum = min(entry.free_energy_eV_per_atom for entry in candidates)
            above_hull = (point.energy_above_hull_eV_per_atom
                          + selected[0].free_energy_eV_per_atom - minimum)
            values[point.temperature_K].append(max(0.0, above_hull))
            label = json.dumps(sorted(point.decomposition))
            counts = decompositions[point.temperature_K]
            counts[label] = counts.get(label, 0) + 1
    return {"target_phase_id": phase_id, "source": settings["source"], "covariance_basis": settings["covariance_basis"],
            "scope": "conditional Gaussian input uncertainty; excludes omitted phases and unspecified model discrepancy",
            "samples": samples, "points": [{"temperature_K": temperature,
                "energy_above_hull_interval_95_eV_atom": np.quantile(values[temperature], [0.025, 0.975]).tolist(),
                "probability_within_stability_tolerance": float(np.mean(np.asarray(values[temperature]) <= tolerance)),
                "decomposition_frequencies": decompositions[temperature]} for temperature in temperatures]}


def gibbs_minimum(volumes, free_energies, pressure_GPa, fit_tolerance):
    volumes = np.asarray(volumes, dtype=float)
    energies = np.asarray(free_energies, dtype=float)
    if (len(volumes) < 5 or energies.shape != volumes.shape
            or not np.isfinite(volumes).all() or not np.isfinite(energies).all()
            or np.any(volumes <= 0) or np.any(np.diff(volumes) <= 0)):
        raise ValueError("Gibbs minimization requires at least five increasing positive volumes")
    pressure = finite(pressure_GPa, "pressure") / GPA_PER_EV_A3
    tolerance = finite(fit_tolerance, "volume fit tolerance")
    if tolerance <= 0:
        raise ValueError("volume fit tolerance must be positive")
    gibbs = energies + pressure * volumes
    index = int(np.argmin(gibbs))
    if index in (0, len(volumes) - 1):
        raise ValueError("Gibbs minimum is not bracketed by the volume grid; expand the grid")
    center = volumes[index]
    local = slice(index - 1, index + 2)
    coefficients = np.polyfit(volumes[local] - center, gibbs[local], 2)
    if coefficients[0] <= 0:
        raise ValueError("nonpositive bulk curvature at the volume minimum")
    minimum = center - coefficients[1] / (2 * coefficients[0])
    if not volumes[index - 1] < minimum < volumes[index + 1]:
        raise ValueError("interpolated volume minimum escaped its bracket")
    broad = np.polyfit(volumes - center, gibbs, 2)
    residual = float(np.max(np.abs(np.polyval(broad, volumes - center) - gibbs)))
    if residual > tolerance:
        raise ValueError("volume interpolation is not converged; refine the grid or use an EOS fit")
    return {"volume_A3_per_atom": float(minimum),
            "gibbs_free_energy_eV_atom": float(np.polyval(coefficients, minimum - center)),
            "bulk_modulus_GPa": float(2 * coefficients[0] * minimum * GPA_PER_EV_A3),
            "fit_residual_eV_atom": residual}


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


def reduce_phase(phase, temperatures, model, reference, nuclear_statistics="quantum_harmonic_classical_correction"):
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
            if configuration.get("n_atoms", n_atoms) != n_atoms:
                raise ValueError("all configurations in a finite-cell partition must have the same atom count")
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
                    harmonic_field = ("classical_free_energy_eV_atom" if nuclear_statistics == "classical"
                                      else "quantum_free_energy_eV_atom")
                    harmonic = finite(phonons[harmonic_field], "harmonic free energy")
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
                    coupled = absolute.get("contains") == ["static", "vibrational", "anharmonic", "magnetic"]
                    if not coupled and absolute.get("contains") != ["static", "vibrational", "anharmonic"]:
                        raise ValueError("absolute reference must include static, vibrational and anharmonic terms only")
                    if coupled and (len(magnetic_states) != 1 or state["degeneracy"] != 1
                                    or "continuous_spin" in sample
                                    or configuration.get("magnetic_approximation") != "coupled_spin_lattice"
                                    or not absolute.get("hamiltonian_sha256")):
                        raise ValueError("joint spin-lattice references replace, rather than add to, a magnetic ensemble")
                    if coupled:
                        require_evidence(absolute.get("hamiltonian_validity", {}), "coupled magnetic Hamiltonian")
                        if (not absolute.get("calibration_source") or not absolute.get("validation_source")
                                or absolute["calibration_source"] == absolute["validation_source"]):
                            raise ValueError("joint magnetic reference requires independent calibration and validation provenance")
                    if absolute.get("normalization_established") is not True:
                        raise ValueError("a temperature-dependent effective phonon spectrum alone is not an absolute free energy")
                    if absolute.get("quantum_statistics") != nuclear_statistics:
                        raise ValueError("absolute and harmonic phase references must use the same nuclear statistics")
                    if (absolute.get("reference", "").startswith("bounded_labelled_Einstein")
                            and configuration.get("basin_assignment_complete") is not True):
                        raise ValueError("labelled-basin references require complete, nonoverlapping basin assignments and degeneracies")
                    if absolute.get("reference", "").startswith("bounded_labelled_Einstein"):
                        assignment = require_evidence(configuration.get("basin_assignment_evidence", {}), "basin assignments")
                        if assignment.get("measure") != "labelled_sites_no_factorial":
                            raise ValueError("labelled-site references must not receive an additional particle factorial")
                    if (absolute.get("model_sha256") != model
                            or absolute.get("structure_sha256") != configuration["structure_sha256"]
                            or absolute.get("temperature_K") != temperature
                            or absolute.get("volume_A3_per_atom") != volume):
                        raise ValueError("absolute free-energy reference identity mismatch")
                    total = finite(absolute["free_energy_eV_atom"], "absolute free energy") + correction
                    absolute_error = finite(absolute["uncertainty_eV_atom"], "absolute uncertainty")
                    if absolute_error < 0:
                        raise ValueError("absolute uncertainty cannot be negative")
                    uncertainty += absolute_error
                else:
                    raise ValueError(f"unknown free-energy reference {reference_kind}")
                if "continuous_spin" in sample:
                    spin = require_evidence(sample["continuous_spin"], "continuous spin correction")
                    if (len(magnetic_states) != 1 or state["degeneracy"] != 1
                            or configuration.get("magnetic_approximation") != "separable_classical_spin"):
                        raise ValueError("continuous spin correction must replace a discrete magnetic ensemble under an explicit separability approximation")
                    if (spin.get("structure_sha256") != configuration["structure_sha256"]
                            or spin.get("energy_reference") != reference or spin.get("temperature_K") != temperature
                            or spin.get("definition") != "F_spin(T)-E_spin(reference)"
                            or not spin.get("exchange_model_id")):
                        raise ValueError("continuous spin correction reference identity mismatch")
                    if state.get("spin_reference_energy_eV_atom") != spin.get("reference_spin_energy_eV_atom"):
                        raise ValueError("base-state spin energy must match the subtracted spin reference")
                    validity = require_evidence(spin.get("validity", {}), "spin Hamiltonian validation")
                    temperature_range = validity.get("temperature_range_K", [])
                    if (len(temperature_range) != 2 or not all(math.isfinite(value) for value in temperature_range)
                            or not temperature_range[0] <= temperature <= temperature_range[1]):
                        raise ValueError("spin model is being extrapolated beyond its validated temperature range")
                    if not all(validity.get(key) is True for key in (
                        "exchange_validated", "longitudinal_effects_assessed", "spin_lattice_coupling_assessed",
                    )):
                        raise ValueError("fixed-length separable spins require explicit validation of omitted magnetic physics")
                    spin_error = finite(spin["uncertainty_eV_atom"], "spin uncertainty")
                    if spin_error < 0:
                        raise ValueError("spin uncertainty cannot be negative")
                    total += finite(spin["delta_free_energy_eV_atom"], "spin free energy")
                    uncertainty += spin_error
                if uncertainty < 0:
                    raise ValueError("uncertainty cannot be negative")
                magnetic_rows.append({"free_energy_eV_atom": total, "degeneracy": state["degeneracy"]})
                magnetic_uncertainties.append(uncertainty)
            ordering_states.append({"free_energy_eV_atom": partition(magnetic_rows, temperature, n_atoms),
                                    "degeneracy": configuration["degeneracy"]})
            uncertainty_bounds.append(max(magnetic_uncertainties))
        rows.append({"phase_id": phase["phase_id"], "formula": phase["formula"],
                     "method_signature": f"{model}:{reference}:{nuclear_statistics}:finite-cell-ensemble",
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
    statistics = plan.get("nuclear_statistics", "quantum_harmonic_classical_correction")
    if statistics not in ("classical", "quantum_harmonic_classical_correction"):
        raise ValueError("unsupported nuclear statistics")
    if not model or not reference:
        raise ValueError("model and energy reference must be explicit")
    entries, names, equilibria = [], set(), []
    for phase in plan["phases"]:
        if phase["phase_id"] in names:
            raise ValueError("duplicate phase id")
        names.add(phase["phase_id"])
        if plan.get("require_scientific_validation"):
            studies = phase.get("convergence_studies", {})
            for study in studies.values():
                if (study.get("model_sha256") != model or study.get("phase_id") != phase["phase_id"]
                        or study.get("temperatures_K") != temperatures):
                    raise ValueError("convergence evidence model, phase or temperature identity mismatch")
            checks = assess_convergence(studies)
            if not all(check["passed"] for check in checks.values()):
                raise ValueError(f"phase {phase['phase_id']} failed convergence studies: {checks}")
        if "pressure_GPa" in plan:
            if phase.get("volume_grid_converged") is not True:
                raise ValueError("pressure-dependent phases require independent volume-grid convergence")
            samples = phase.get("volume_samples", [])
            if len(samples) < 5:
                raise ValueError("every constant-pressure phase requires at least five complete volume samples")
            for sample in samples:
                shape = require_evidence(sample.get("shape_relaxation", {}), "finite-temperature cell shape")
                if (shape.get("model_sha256") != model
                        or shape.get("temperature_grid_K") != temperatures
                        or shape.get("pressure_GPa") != plan["pressure_GPa"]
                        or shape.get("internal_coordinates_relaxed") is not True
                        or shape.get("volume_A3_per_atom") != sample["volume_A3_per_atom"]):
                    raise ValueError("volume samples require model-matched temperature-dependent shape/internal-coordinate relaxation")
                residual = finite(shape["max_deviatoric_stress_GPa"], "deviatoric stress")
                tolerance = finite(plan["hydrostatic_stress_tolerance_GPa"], "hydrostatic stress tolerance")
                if tolerance <= 0 or residual < 0 or residual > tolerance:
                    raise ValueError("volume sample is not hydrostatic within the requested stress tolerance")
            reduced = [reduce_phase({**phase, **sample}, temperatures, model, reference, statistics) for sample in samples]
            volumes = [sample["volume_A3_per_atom"] for sample in samples]
            for index, temperature in enumerate(temperatures):
                values = [rows[index]["configurational_free_energy_eV_per_atom"] for rows in reduced]
                minimum = gibbs_minimum(volumes, values, plan["pressure_GPa"], plan["volume_fit_tolerance_eV_atom"])
                equilibria.append({"phase_id": phase["phase_id"], "temperature_K": temperature,
                                   "pressure_GPa": plan["pressure_GPa"], **minimum})
                entry = dict(reduced[0][index])
                entry["configurational_free_energy_eV_per_atom"] = minimum["gibbs_free_energy_eV_atom"]
                entry["free_energy_uncertainty_eV_per_atom"] = max(rows[index]["free_energy_uncertainty_eV_per_atom"] for rows in reduced) + minimum["fit_residual_eV_atom"]
                entry["method_signature"] += f":P={plan['pressure_GPa']}GPa"
                entries.append(entry)
        else:
            entries.extend(reduce_phase(phase, temperatures, model, reference, statistics))
    if not entries:
        raise ValueError("no complete phase evidence")
    return {"schema": "matsim_agents.finite_temperature_bundle.v1", "temperatures_K": temperatures,
            "target_formula": plan["target_formula"], "entries": entries,
            "notes": {"scope": ("constant-pressure finite-cell Gibbs hull, subject to supplied phase set and volume convergence"
                                 if "pressure_GPa" in plan else "fixed-volume finite-cell Helmholtz hull"),
                      "nuclear_statistics": statistics,
                      "pressure_GPa": plan.get("pressure_GPa"),
                      "equilibrium_volumes": equilibria,
                      "anharmonic_approximation": "classical coupling integration; quantum harmonic baseline only when explicitly selected",
                      "missing_phases_are_not_inferred": True}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    raw = args.evidence.read_bytes()
    plan = json.loads(raw)
    bundle = assemble(plan)
    if args.audit_only:
        evidence_hash = hashlib.sha256(json.dumps({key: value for key, value in plan.items()
            if key != "independent_review"}, sort_keys=True).encode()).hexdigest()
        audit = {"evidence_sha256": evidence_hash, "assembled_entries": len(bundle["entries"]),
                 "model_sha256": plan["model_sha256"], "assumptions": bundle["notes"],
                 "independent_review_completed": False,
                 "review_required": ["partition measures and basin multiplicities", "energy reference subtraction",
                    "nuclear statistics consistency", "magnetic Hamiltonian validity and omitted interactions",
                    "finite-size and integration convergence", "hydrostatic cell shape and internal coordinates",
                    "uncertainty covariance and missing-phase/model-discrepancy coverage"]}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
        return 0
    bundle["notes"]["evidence_sha256"] = hashlib.sha256(raw).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n")
    if args.report:
        from matsim_agents.science.thermodynamics.finite_temperature import FiniteTemperatureEntry, finite_temperature_hull
        entries = [FiniteTemperatureEntry(**entry) for entry in bundle["entries"]]
        hull = finite_temperature_hull(entries, bundle["temperatures_K"], bundle["target_formula"])
        report = {"schema": "studio.phase_free_energy_report.v1", "hull": hull.model_dump(mode="json"),
                  "entries": bundle["entries"], "assumptions": bundle["notes"],
                  "scope": bundle["notes"]["scope"]}
        if "uncertainty" in plan:
            report["uncertainty"] = hull_uncertainty(entries, bundle["temperatures_K"], bundle["target_formula"], plan["uncertainty"])
        report["production_ready"] = False
        if plan.get("require_scientific_validation"):
            review = require_evidence(plan.get("independent_review", {}), "independent scientific review")
            if review.get("evidence_sha256") != hashlib.sha256(json.dumps({key: value for key, value in plan.items()
                if key != "independent_review"}, sort_keys=True).encode()).hexdigest():
                raise ValueError("independent review does not cover this evidence plan")
            if not review.get("reviewer") or review.get("normalization_approved") is not True:
                raise ValueError("independent normalization review is required")
            if "uncertainty" not in report:
                raise ValueError("production scientific validation requires uncertainty propagation")
            report["production_ready"] = True
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())