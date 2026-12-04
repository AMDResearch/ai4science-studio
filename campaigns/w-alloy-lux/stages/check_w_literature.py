#!/usr/bin/env python3
"""Compare W host_properties results with the literature values quoted in the engine example
(examples/materials_properties/w_bcc_hydragnn.yaml header). Reports only; a missing file or key is "NOT FOUND", never a pass.
File names and keys are the engine's (verified identical at the pin 4f8821c5):
  <stage>.json written by workflows/materials_properties/runner.py:207,226; stage names from _stage_plan (runner.py:71-90).
  equilibrium.json   lattice_parameter_A, bulk_modulus_GPa           equilibrium.py:76-80
  surface_<hkl>.json gamma_fit_J_m2                                  science/extended_defects/surfaces.py:39 (via defect_stage.py:53)
  stacking_fault_<name>.json unstable_J_m2                           science/extended_defects/stacking_faults.py:93
  grain_boundary_<name>.json best.gamma_J_m2                         grain_boundaries.py:164,170 (GBResult.best: GBTrial)
  phonons.json qha[].{temperature_K, thermal_expansion_per_K}        phonon_stage.py:96-106, science/phonons/qha.py:42-48
  diffusion_dumbbell.json arrhenius.activation_energy_eV             diffusion_stage.py:114-138 (no literature value in the example: reported only)
Usage: check_w_literature.py <W output dir>   (exit 1 if any value is outside its window or not found)"""
import json, pathlib, sys

d = pathlib.Path(sys.argv[1])

def load(name):
    f = d / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None

def qha_300(ph):
    for p in (ph or {}).get("qha") or []:
        if abs(p.get("temperature_K", -1) - 300.0) < 1e-6:
            return p.get("thermal_expansion_per_K")

# (label, file stem, getter, (lo, hi) literature window or None, unit)
CHECKS = [
    ("lattice a", "equilibrium", lambda r: r.get("lattice_parameter_A"), (3.14, 3.19), "A"),
    ("bulk modulus", "equilibrium", lambda r: r.get("bulk_modulus_GPa"), (290, 330), "GPa"),
    ("gamma(110)", "surface_110", lambda r: r.get("gamma_fit_J_m2"), (2.9, 3.5), "J/m2"),
    ("gamma(100)", "surface_100", lambda r: r.get("gamma_fit_J_m2"), (3.6, 4.4), "J/m2"),
    ("GSF {110}<111> unstable", "stacking_fault_gsf_110_111", lambda r: r.get("unstable_J_m2"), (1.5, 2.0), "J/m2"),
    ("Sigma5(310) GB", "grain_boundary_sigma5_310", lambda r: (r.get("best") or {}).get("gamma_J_m2"), (2.1, 2.8), "J/m2"),
    ("alpha(300K)", "phonons", qha_300, (3.5e-6, 5.5e-6), "1/K"),
    ("dumbbell Ea (no literature window)", "diffusion_dumbbell", lambda r: (r.get("arrhenius") or {}).get("activation_energy_eV"), None, "eV"),
]

bad = 0
for name, stem, get, win, unit in CHECKS:
    r = load(stem)
    val = get(r) if r is not None else None
    if val is None:
        print(f"{name}: NOT FOUND ({stem}.json)"); bad += 1
    elif win is None:
        print(f"{name}: {val:.4g} {unit} (reported only)")
    else:
        ok = win[0] <= val <= win[1]
        bad += not ok
        print(f"{name}: {val:.4g} {unit} vs [{win[0]:g},{win[1]:g}] -> {'ok' if ok else 'OUTSIDE'}")
sys.exit(1 if bad else 0)
