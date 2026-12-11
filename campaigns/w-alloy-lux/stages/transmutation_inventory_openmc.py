"""OpenMC depletion of the branch armour under its DEMO-sector spectrum, several irradiated steps, no cooling.

usage: transmutation_inventory_openmc.py <armour.json> <neutron-spectrum.json> <out dir> [years ...]
Runs in the OpenMC venv (no engine deps) and writes <out dir>/inventory-raw.json; the stage validates it into the
engine OpenMCInventory (inventory.json) with the engine Python.
"""

import json
import os
import sys
from pathlib import Path

import openmc
import openmc.deplete as dep

import hashlib


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


YEAR = 365.25 * 86400.0
armour = json.loads(Path(sys.argv[1]).read_text())
spectrum = json.loads(Path(sys.argv[2]).read_text())
out = Path(sys.argv[3])
years = [float(y) for y in sys.argv[4:]] or [0.5, 1.0, 2.0, 5.0]
out.mkdir(parents=True, exist_ok=True)
chain, xs_xml = Path(os.environ["OPENMC_CHAIN_FILE"]), Path(os.environ["OPENMC_CROSS_SECTIONS"])
openmc.config["chain_file"], openmc.config["cross_sections"] = str(chain), str(xs_xml)

material = openmc.Material(material_id=1, name="armour")
for element, fraction in armour["composition"].items():
    material.add_element(element, fraction)
material.set_density("g/cm3", float(armour["density_g_cm3"]))
material.volume, material.depletable = 1.0, True
flux = float(sum(spectrum["flux"]))
micro = dep.MicroXS.from_multigroup_flux(energies=list(spectrum["energy_boundaries"]),
                                         multigroup_flux=list(spectrum["flux"]), chain_file=str(chain))
operator = dep.IndependentOperator(openmc.Materials([material]), [[1.0]], [micro], normalization_mode="source-rate")
marks = [0.0, *(y * YEAR for y in years)]
steps = [b - a for a, b in zip(marks, marks[1:])]
results_path = out / "depletion_results.h5"
dep.CECMIntegrator(operator, steps, source_rates=[flux] * len(steps), timestep_units="s").integrate(path=results_path)

results = dep.Results(results_path)
stored = []
for index, t in enumerate(marks):
    state = results[index].get_material("1")
    state.volume = 1.0
    stored.append(dict(irradiation_time_s=t, cooling_time_s=0.0,
                       atoms={k: float(v) for k, v in state.get_nuclide_atoms().items() if v > 0},
                       mass_kg=float(state.get_mass()) / 1000.0, activity_bq=float(state.get_activity("Bq")),
                       decay_heat_w=float(state.get_decay_heat("W"))))
spec_path = out / "run_spec.json"
spec_path.write_text(json.dumps({"armour": armour, "spectrum": sys.argv[2], "spectrum_identity": spectrum.get("identity"),
                                 "irradiation_years": years, "flux_cm2_s": flux}, indent=2, sort_keys=True))
raw = dict(
    openmc_version=openmc.__version__, nuclear_data_library=xs_xml.parent.name, material_name="armour",
    flux_cm2_s=flux, temperature_K=293.6,
    input_sha256={chain.name: sha256_file(chain), xs_xml.name: sha256_file(xs_xml), spec_path.name: sha256_file(spec_path)},
    output_sha256={results_path.name: sha256_file(results_path)},
    notes=["one-group cross sections collapsed from the branch's DEMO-sector spectrum, fixed over the run",
           "irradiated steps at constant flux, no cooling; full-power years"],
    steps=stored)
(out / "inventory-raw.json").write_text(json.dumps(raw, indent=2))
print(f"wrote {out / 'inventory-raw.json'}: {len(stored)} steps, flux {flux:.3e} n/cm2/s, years {years}")
