#!/usr/bin/env python3
"""Regenerate fixtures/engine_w_properties/*.json from the ENGINE's own result models (run with the engine's python):
  MATSIM_AGENTS_REPO=<checkout> <engine python> gen_engine_fixtures.py
File names follow runner.py:207/226 (`<stage name>.json`, stage names from `_stage_plan`, runner.py:71-90).
Model-derived (pydantic, so a renamed field fails here): surface (science/extended_defects/surfaces.py:35), stacking fault
(stacking_faults.py:89), grain boundary (grain_boundaries.py:164), QHA points (science/phonons/qha.py:42), alloy fit
(science/alloy_thermo/hamiltonians.py:105), Arrhenius (science/diffusion/arrhenius.py:32).
Transcribed from dict literals in code (no model class exists): equilibrium.json (equilibrium.py:76-85) and phonons.json
(phonon_stage.py:46-60,98-106). Numbers are plausible placeholders, NOT results."""
import json, pathlib, sys

out = pathlib.Path(__file__).parent / "engine_w_properties"
out.mkdir(exist_ok=True)
from matsim_agents.science.extended_defects.surfaces import SlabPoint, SurfaceEnergyResult
from matsim_agents.science.extended_defects.stacking_faults import GammaLine, GammaPoint
from matsim_agents.science.extended_defects.grain_boundaries import GBResult, GBTrial
from matsim_agents.science.phonons.qha import QHAPoint
from matsim_agents.science.alloy_thermo.hamiltonians import PairModelFit
from matsim_agents.science.diffusion.arrhenius import ArrheniusFit

def w(name, obj):
    (out / f"{name}.json").write_text(json.dumps(obj, indent=1, sort_keys=True))

w("equilibrium", {"points": [], "n_atoms": 54, "lattice_parameter_A": 3.165, "volume_per_atom_A3": 15.85,
                  "bulk_modulus_GPa": 310.0, "eos_minimum_energy_eV_atom": -12.9, "bulk_energy_eV_atom": -12.9,
                  "fit_rms_eV_atom": 1e-4, "converged": True, "problems": [], "limitations": []})
for m, g in (("110", 3.2), ("100", 4.0)):
    sp = SlabPoint(layers=6, n_atoms=12, energy_eV=-150.0, converged=True, gamma_reference_J_m2=g)
    w(f"surface_{m}", SurfaceEnergyResult(miller=tuple(int(c) for c in m), area_A2=10.0, points=[sp], gamma_fit_J_m2=g,
        bulk_energy_fit_eV_atom=-12.9, bulk_energy_reference_eV_atom=-12.9, gamma_thickest_reference_J_m2=g,
        converged=True).model_dump(mode="json"))
gp = GammaPoint(fraction=0.5, slip_A=(1.4, 0.0), energy_eV=-1.0, gamma_J_m2=1.75, converged=True)
gsf = GammaLine(path_A=(2.7, 0.0), area_A2=10.0, points=[gp], unstable_J_m2=1.75, unstable_fraction=0.5,
                stable_faults=[], converged=True).model_dump(mode="json")
gsf["n_atoms"] = 36
w("stacking_fault_gsf_110_111", gsf)
tr = GBTrial(shift_A=(0.0, 0.0), overlap_A=0.1, n_atoms=40, energy_eV=-500.0, gamma_J_m2=2.4, converged=True)
w("grain_boundary_sigma5_310", GBResult(axis=(0, 0, 1), normal=(3, 1, 0), misorientation_deg=36.87, area_A2=30.0,
                                         best=tr, trials=[tr], converged=True).model_dump(mode="json"))
qha = [QHAPoint(temperature_K=t, volume_A3=15.9 * 54, free_energy_eV=-1.0, bulk_modulus_GPa=300.0, heat_capacity_v_eV_K=1e-3,
                thermal_expansion_per_K=4.5e-6).model_dump() | {"lattice_parameter_A": 3.17} for t in (100.0, 300.0, 600.0)]
w("phonons", {"n_atoms": 54, "force_calculations": 6, "force_constants_converged": True, "n_imaginary": 0, "kind": "bulk",
              "dynamically_stable": True, "max_frequency_THz": 8.0, "mean_frequency_THz": 4.0,
              "frequencies_THz": [0.0, 0.0, 0.0, 3.0, 5.0, 8.0], "harmonic": [], "qha": qha, "converged": True,
              "problems": [], "limitations": []})
ar = ArrheniusFit(activation_energy_eV=1.3, activation_energy_sigma_eV=0.1, prefactor_m2_s=1e-7, ln_prefactor_sigma=0.5,
                  covariance=[[1.0, 0.0], [0.0, 1.0]], reduced_chi2=1.0, temperatures_K=[1200.0, 1600.0, 2000.0]).model_dump(mode="json")
w("diffusion_dumbbell", {"defect": "dumbbell", "n_atoms": 129, "temperatures": {}, "arrhenius": ar, "converged": True,
                         "problems": [], "notes": [], "limitations": []})
fit = PairModelFit.model_construct(model=None, n_structures=30, n_parameters=21, ridge_alpha=1e-6, rms_meV_atom=1.0,
                                   loo_rms_meV_atom=2.5, compositions_varied=True, converged=True, problems=[], limitations=[])
fd = fit.model_dump(mode="json"); fd.pop("model")
w("alloy", {"species": ["W", "Ta", "Cr", "V", "Hf", "Mo"], "training_structures": 30, "fit": fd, "monte_carlo": {},
            "final_configuration_check": {"difference_meV_atom": 1.0, "ok": True}, "converged": True, "problems": [],
            "limitations": [], "finite_temperature_entries": []})
print("wrote", sorted(p.name for p in out.glob("*.json")))
