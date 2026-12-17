#!/usr/bin/env python3
"""Studio-side assembler: build a matsim_agents.finite_temperature_bundle.v1 from host_properties and alloy_sro_mc outputs.
Entries: per element (equilibrium bulk energy + harmonic phonon frequencies of the supercell, at each temperature) plus the
alloy `finite_temperature_entries` emitted by the engine alloy stage. Nothing is invented: missing inputs are skipped and listed.
Usage: assemble_ft_bundle.py <OUTPUT_DIR> <bundle.json> [T1,T2,...]"""
import json, pathlib, sys

# Engine outputs (verified identical at the pin 4f8821c5):
#   equilibrium.json: converged, bulk_energy_eV_atom        workflows/materials_properties/equilibrium.py:71-80
#   phonons.json: n_atoms, n_imaginary, frequencies_THz     phonon_stage.py:46-51 (frequencies in THz, the supercell mode set)
#   alloy.json: finite_temperature_entries                  alloy_stage.py:127,149
# Files are <stage>.json (runner.py:207,226); the alloy stage writes alloy.json under the Studio OUTPUT_DIR/alloy/out.
THZ = 1e12
root = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
temps = [float(t) for t in (sys.argv[3] if len(sys.argv) > 3 else "300,600,1000,1500").split(",")]
entries, skipped = [], []
for el in ("W", "Ta", "Cr", "V", "Hf", "Mo"):
    d = root / "host" / el
    try:
        eq = json.loads((d / "equilibrium.json").read_text())
        ph = json.loads((d / "phonons.json").read_text())
    except FileNotFoundError as e:
        skipped.append(f"{el}: {e.filename} missing"); continue
    freqs = [f * THZ for f in ph.get("frequencies_THz", []) if f > 1e-3]     # drops acoustic zeros and imaginary modes
    if not freqs or not eq.get("converged", False):
        skipped.append(f"{el}: no real phonon modes or E(V) not converged ({ph.get('n_imaginary')} imaginary)"); continue
    # One entry per element: the engine re-evaluates entries that are not temperature-sampled at every requested
    # temperature (static energy + harmonic free energy), and refuses duplicate phase IDs at one temperature.
    entries.append({"phase_id": f"{el}-bcc", "formula": el, "method_signature": "hydragnn-branch7-omat24:harmonic",
                    "temperature_K": temps[0], "static_energy_eV_per_atom": eq["bulk_energy_eV_atom"],
                    "n_atoms": ph["n_atoms"], "vibrational_frequencies_hz": freqs})
alloy = root / "alloy" / "out" / "alloy.json"
if alloy.exists():
    for e in json.loads(alloy.read_text()).get("finite_temperature_entries", []):
        entries.append(e)
else:
    skipped.append("alloy: alloy.json missing")
if not entries:
    sys.exit("no entries could be assembled: " + "; ".join(skipped))
out.write_text(json.dumps({"schema": "matsim_agents.finite_temperature_bundle.v1", "temperatures_K": temps,
                           "entries": entries, "notes": {"skipped": skipped,
                           "caveat": "Hf/Cr bcc elements may be dynamically unstable or magnetic; alloy entries carry no vibrational term"}}, indent=1))
print(f"{len(entries)} entries -> {out}; skipped: {skipped or 'none'}")
