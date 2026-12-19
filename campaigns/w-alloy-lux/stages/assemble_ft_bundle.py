#!/usr/bin/env python3
"""Studio-side assembler: build a matsim_agents.finite_temperature_bundle.v1 from host_properties and alloy_sro_mc outputs.
Only complete, stable elemental harmonic entries are evaluated. Alloy configurational terms are kept as separate diagnostics.
Usage: assemble_ft_bundle.py <OUTPUT_DIR> <bundle.json> [T1,T2,...]"""
import json, math, pathlib, sys

# Engine outputs (verified identical at the pin 4f8821c5):
#   equilibrium.json: converged, bulk_energy_eV_atom        workflows/materials_properties/equilibrium.py:71-80
#   phonons.json: n_atoms, n_imaginary, frequencies_THz     phonon_stage.py:46-51 (frequencies in THz, the supercell mode set)
#   alloy.json: finite_temperature_entries                  alloy_stage.py:127,149
# Files are <stage>.json (runner.py:207,226); the alloy stage writes alloy.json under the Studio OUTPUT_DIR/alloy/out.
THZ = 1e12
root = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
temps = [float(t) for t in (sys.argv[3] if len(sys.argv) > 3 else "300,600,1000,1500").split(",")]
entries, skipped, alloy_diagnostics = [], [], []
for el in ("W", "Ta", "Cr", "V", "Hf", "Mo"):
    d = root / "host" / el
    if el in ("Hf", "Cr"):
        skipped.append(f"{el}: bcc/fixed-magnetic host is not an equilibrium thermodynamic reference")
        continue
    try:
        eq = json.loads((d / "equilibrium.json").read_text())
        ph = json.loads((d / "phonons.json").read_text())
    except FileNotFoundError as e:
        skipped.append(f"{el}: {e.filename} missing"); continue
    raw = ph.get("frequencies_THz", [])
    stable = (ph.get("converged") is True and ph.get("dynamically_stable") is True
              and ph.get("n_imaginary") == 0 and ph.get("force_constants_converged") is True)
    if not stable or not eq.get("converged", False):
        skipped.append(f"{el}: unstable, unconverged, or incomplete phonon evidence"); continue
    if len(raw) != 3 * ph["n_atoms"] or any(not math.isfinite(f) or f < -1e-3 for f in raw):
        skipped.append(f"{el}: invalid or incomplete phonon spectrum"); continue
    freqs = [f * THZ for f in raw if f > 1e-3]
    if len(raw) - len(freqs) != 3:
        skipped.append(f"{el}: expected exactly three translational zero modes"); continue
    convergence_path = d / "phonon-convergence.json"
    study_path = root / "finite-temperature/phonon-studies" / el / "phonon-convergence.json"
    if study_path.is_file():
        convergence_path = study_path
    if not convergence_path.is_file():
        skipped.append(f"{el}: no supercell/displacement/mesh convergence record"); continue
    convergence = json.loads(convergence_path.read_text())
    specification = convergence.get("specification") or {}
    composition = convergence.get("composition") or {}
    if (convergence.get("passed") is not True or composition != {el: 1.0}
            or specification.get("phase") != "bcc"
            or not convergence.get("model", {}).get("model_sha256")):
        skipped.append(f"{el}: invalid, mismatched or failed convergence record"); continue
    qualification = root / "mlip-qualification/model-qualification.json"
    if (not qualification.is_file() or json.loads(qualification.read_text()).get("model_sha256")
            != convergence["model"]["model_sha256"]):
        skipped.append(f"{el}: convergence study does not match the campaign model"); continue
    spectrum = convergence.get("thermodynamic_spectrum") or {}
    freqs = spectrum.get("frequencies_hz", [])
    normalization = spectrum.get("normalization_atoms", 0)
    if (normalization <= 0 or len(freqs) != 3 * normalization
            or any(not math.isfinite(value) or value <= 0 for value in freqs)):
        skipped.append(f"{el}: convergence study lacks a complete stable thermodynamic spectrum"); continue
    # One entry per element: the engine re-evaluates entries that are not temperature-sampled at every requested
    # temperature (static energy + harmonic free energy), and refuses duplicate phase IDs at one temperature.
    entries.append({"phase_id": f"{el}-bcc", "formula": el,
                    "method_signature": f"{convergence['model']['model_sha256']}:elemental-bcc:harmonic-diagnostic",
                    "temperature_K": temps[0], "static_energy_eV_per_atom": convergence["static_energy_eV_atom"],
                    "n_atoms": normalization, "vibrational_frequencies_hz": freqs})
alloy = root / "alloy" / "out" / "alloy.json"
if alloy.exists():
    for e in json.loads(alloy.read_text()).get("finite_temperature_entries", []):
        alloy_diagnostics.append(e)
else:
    skipped.append("alloy: alloy.json missing")
if not entries:
    sys.exit("no entries could be assembled: " + "; ".join(skipped))
assessment = {
    "phase_stability_assessable": False,
    "scope": "elemental harmonic diagnostics, not an alloy phase diagram",
    "required_evidence": [
        "Representative relaxed alloy compositions and ordering states with consistent magnetic inputs",
        "Converged supercell, displacement-amplitude and reciprocal-mesh studies for every compared phase",
        "Vibrational and configurational contributions on the same model and energy reference for all phases",
        "Equilibrium hcp Hf reference, and explicitly declared Cr magnetic states",
        "Anharmonic, magnetic-disorder and electronic free-energy assessment over the claimed temperature range",
    ],
    "excluded_inputs": skipped,
    "high_temperature_validity_established": False,
}
out.with_name("scientific-readiness.json").write_text(json.dumps(assessment, indent=2) + "\n")
out.write_text(json.dumps({"schema": "matsim_agents.finite_temperature_bundle.v1", "temperatures_K": temps,
                           "entries": entries, "notes": {"skipped": skipped,
                           "scope": "elemental harmonic diagnostics only; not alloy phase stability",
                           "alloy_configurational_diagnostics": alloy_diagnostics,
                           "caveat": "Alloy entries lack vibrations and are excluded from comparisons. Bcc Hf is a metastable diagnostic, not an equilibrium reference. Magnetic and anharmonic free energies are not computed."}}, indent=1))
print(f"{len(entries)} entries -> {out}; skipped: {skipped or 'none'}")
