#!/usr/bin/env python3
"""Fixed-DOS electronic Helmholtz correction with electron-number-conserving chemical potential."""
from __future__ import annotations

import argparse
import hashlib
import json
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, xlogy

KB = 8.617333262145e-5


def integrate(energy, values):
    return float(np.sum(np.diff(energy) * (values[:-1] + values[1:]) / 2))


def correction(energy, dos, electrons, temperature, n_atoms):
    energy, dos = np.asarray(energy, dtype=float), np.asarray(dos, dtype=float)
    if (energy.ndim != 1 or dos.shape != energy.shape or len(energy) < 5
            or not np.isfinite(energy).all() or not np.isfinite(dos).all()
            or np.any(np.diff(energy) <= 0) or np.any(dos < 0)):
        raise ValueError("DOS must be finite, nonnegative and defined on an increasing energy grid")
    if (not all(math.isfinite(value) for value in (electrons, temperature, n_atoms))
            or not 0 < electrons < integrate(energy, dos) or temperature <= 0
            or isinstance(n_atoms, bool) or int(n_atoms) != n_atoms or n_atoms < 1):
        raise ValueError("invalid electron count, temperature or atom count")
    def zero_count(fermi):
        mask = energy < fermi
        grid = np.r_[energy[mask], fermi]
        density = np.r_[dos[mask], np.interp(fermi, energy, dos)]
        return integrate(grid, density)
    fermi = brentq(lambda value: zero_count(value) - electrons, energy[0], energy[-1])
    occupied = energy < fermi
    zero_grid = np.r_[energy[occupied], fermi]
    zero_dos = np.r_[dos[occupied], np.interp(fermi, energy, dos)]
    baseline = integrate(zero_grid, zero_dos * zero_grid)
    kt = KB * temperature
    chemical_potential = brentq(lambda value: integrate(energy, dos * expit((value - energy) / kt)) - electrons,
                               energy[0] - 100 * kt, energy[-1] + 100 * kt)
    occupations = expit((chemical_potential - energy) / kt)
    if occupations[0] < 1 - 1e-8 or occupations[-1] > 1e-8:
        raise ValueError("DOS energy range does not cover the thermal occupation tails")
    entropy = -KB * integrate(energy, dos * (xlogy(occupations, occupations)
                                           + xlogy(1 - occupations, 1 - occupations)))
    free = integrate(energy, dos * occupations * energy) - temperature * entropy
    return {"delta_free_energy_eV_atom": (free - baseline) / n_atoms,
            "chemical_potential_eV": chemical_potential, "zero_temperature_fermi_eV": fermi,
            "entropy_eV_K_atom": entropy / n_atoms}


def main():
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dos", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.dos.read_bytes()
    data = json.loads(raw)
    if data.get("dos_units") != "states/eV/cell_including_all_spins":
        raise ValueError("DOS normalization must include all spins per calculation cell")
    for key in ("source", "structure_sha256", "energy_reference", "dft_physics_sha256"):
        if not data.get(key):
            raise ValueError(f"DOS evidence requires {key}")
    rows = []
    if not data["temperatures_K"] or len(set(data["temperatures_K"])) != len(data["temperatures_K"]):
        raise ValueError("electronic temperatures must be nonempty and distinct")
    if not math.isfinite(data["grid_tolerance_eV_atom"]) or data["grid_tolerance_eV_atom"] <= 0:
        raise ValueError("grid tolerance must be finite and positive")
    for temperature in data["temperatures_K"]:
        full = correction(data["energies_eV"], data["dos"], data["electrons"], temperature, data["n_atoms"])
        coarse = correction(data["energies_eV"][::2], data["dos"][::2], data["electrons"], temperature, data["n_atoms"])
        uncertainty = abs(full["delta_free_energy_eV_atom"] - coarse["delta_free_energy_eV_atom"])
        rows.append({**full, "temperature_K": temperature, "uncertainty_eV_atom": uncertainty,
                 "structure_sha256": data["structure_sha256"], "energy_reference": data["energy_reference"],
                     "definition": "F_el(T)-F_el(0)", "source": str(args.dos.resolve()),
                     "converged": (uncertainty <= data["grid_tolerance_eV_atom"]
                                   and data.get("kpoint_converged") is True)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"schema": "studio.electronic_free_energy.v1", "rows": rows,
        "dos_sha256": hashlib.sha256(raw).hexdigest(), "structure_sha256": data["structure_sha256"],
        "energy_reference": data["energy_reference"], "dft_physics_sha256": data["dft_physics_sha256"],
        "approximation": "fixed zero-temperature DOS; not self-consistent finite-temperature Mermin DFT",
        "source": data["source"]}, indent=2, allow_nan=False) + "\n")
    return 0 if rows and all(row["converged"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())