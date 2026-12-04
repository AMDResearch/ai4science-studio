#!/usr/bin/env python3
"""Compare W host_properties results with the literature values quoted in the engine example. Reports only;
a missing key is "not found", never a pass. Usage: check_w_literature.py <W output dir>"""
import json, sys, pathlib

d = pathlib.Path(sys.argv[1])
# name: (file glob, key to find recursively, (lo, hi), units)
CHECKS = [
    ("lattice a", "equilibrium.json", "lattice_parameter_A", (3.14, 3.19), "A"),
    ("bulk modulus", "equilibrium.json", "bulk_modulus_GPa", (290, 330), "GPa"),
    ("gamma(110)", "surface*110*.json", "gamma_fit_J_m2", (2.9, 3.5), "J/m2"),
    ("gamma(100)", "surface*100*.json", "gamma_fit_J_m2", (3.6, 4.4), "J/m2"),
    ("GSF unstable", "gsf*.json", "unstable_J_m2", (1.5, 2.0), "J/m2"),
    ("Sigma5(310) GB", "*sigma5*.json", "gamma_J_m2", (2.1, 2.8), "J/m2"),
    ("alpha(300K)", "phonons.json", "thermal_expansion_per_K", (3.5e-6, 5.5e-6), "1/K"),
]

def find(o, key):
    if isinstance(o, dict):
        if key in o and isinstance(o[key], (int, float)):
            return o[key]
        for v in o.values():
            r = find(v, key)
            if r is not None:
                return r
    elif isinstance(o, list):
        for v in o:
            r = find(v, key)
            if r is not None:
                return r
    return None

bad = 0
for name, pat, key, (lo, hi), unit in CHECKS:
    val = None
    for f in sorted(d.glob(pat)):
        val = find(json.loads(f.read_text()), key)
        if val is not None:
            break
    if val is None:
        print(f"{name}: NOT FOUND ({pat}:{key})"); bad += 1
    else:
        ok = lo <= val <= hi
        bad += not ok
        print(f"{name}: {val:.4g} {unit} vs [{lo:g},{hi:g}] -> {'ok' if ok else 'OUTSIDE'}")
sys.exit(1 if bad else 0)
