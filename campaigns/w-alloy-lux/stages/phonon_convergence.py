#!/usr/bin/env python3
"""Converge harmonic phonons for explicit crystal, alloy-ordering and magnetic configurations."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def compare(rows, tolerance_eV_atom, frequency_tolerance_THz):
    baseline = rows[0]
    failures = []
    for row in rows:
        if row["min_frequency_THz"] <= 0:
            failures.append(f"{row['label']}: imaginary or zero modes on shifted mesh")
        if (not row["free_energy_eV_atom"] or not baseline["free_energy_eV_atom"]
            or len(row["free_energy_eV_atom"]) != len(baseline["free_energy_eV_atom"])):
            failures.append(f"{row['label']}: incomplete temperature grid")
            continue
        difference = max(abs(value - reference) for value, reference in
                         zip(row["free_energy_eV_atom"], baseline["free_energy_eV_atom"]))
        if not math.isfinite(difference) or difference > tolerance_eV_atom:
            failures.append(f"{row['label']}: vibrational free-energy difference {difference} eV/atom")
        if len(row["probe_frequencies_THz"]) != len(baseline["probe_frequencies_THz"]):
            failures.append(f"{row['label']}: inconsistent probe mode counts")
            continue
        frequency_difference = max(abs(value - reference) for value, reference in
                                   zip(row["probe_frequencies_THz"], baseline["probe_frequencies_THz"]))
        if not math.isfinite(frequency_difference) or frequency_difference > frequency_tolerance_THz:
            failures.append(f"{row['label']}: phonon frequency difference {frequency_difference} THz")
    return failures


def study(specification, model_path, out):
    from ase.io import read
    from ase.phonons import Phonons
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.backends.mlip.gate import model_hash
    from matsim_agents.science.phonons.thermo import harmonic_free_energy_eV

    config = load_mlip_config(model_path)
    atoms = read(specification["structure"])
    if not atoms.pbc.all():
        raise ValueError("bulk phonon structures must be periodic in all directions")
    if any(not specification.get(key) for key in ("magnetic_state", "ordering", "phase")):
        raise ValueError("each structure requires explicit phase, magnetic_state and ordering provenance")
    atoms.calc = make_mlip_calculator(config)
    max_force = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    static_energy = float(atoms.get_potential_energy()) / len(atoms)
    if not math.isfinite(max_force) or max_force > 0.01:
        raise ValueError(f"structure is not an ionic minimum: maximum force {max_force} eV/A")
    supercells = specification["supercells"]
    meshes = specification["meshes"]
    amplitudes = specification["displacements_A"]
    if len(supercells) < 2 or len(set(meshes)) < 2 or len(set(amplitudes)) < 2:
        raise ValueError("supply at least two supercells, meshes and displacement amplitudes")
    if any(len(size) != 3 or any(int(value) != value or value < 1 for value in size) for size in supercells):
        raise ValueError("supercells must be positive integer triples")
    if len({tuple(size) for size in supercells}) != len(supercells):
        raise ValueError("supercells must be distinct")
    if any(int(mesh) != mesh or mesh < 2 for mesh in meshes) or any(not 0 < delta < 0.1 for delta in amplitudes):
        raise ValueError("invalid mesh or displacement amplitude")
    temperatures = specification["temperatures_K"]
    if not temperatures or any(not math.isfinite(value) or value < 0 for value in temperatures):
        raise ValueError("temperatures must be finite and nonnegative")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    probes = np.array([[0.125, 0.125, 0.125], [0.25, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0.5]])
    for size in supercells:
        for delta in amplitudes:
            label = f"{'x'.join(map(str, size))}-d{delta}"
            phonons = Phonons(atoms, atoms.calc, supercell=tuple(size), delta=delta, name=str(out / label))
            phonons.run()
            phonons.read(acoustic=True)
            probe = np.asarray(phonons.band_structure(probes, verbose=False)).ravel() / 4.135667696e-3
            for mesh in meshes:
                coordinates = (np.arange(mesh) + 0.5) / mesh
                coordinates -= np.round(coordinates)
                grid = np.array(np.meshgrid(coordinates, coordinates, coordinates)).reshape(3, -1).T
                energies = np.asarray(phonons.band_structure(grid, verbose=False)).ravel()
                frequencies = energies / 4.135667696e-3
                stable = bool(np.isfinite(frequencies).all() and frequencies.min() > 0)
                free = [harmonic_free_energy_eV((frequencies * 1e12).tolist(), temperature)
                        / (len(atoms) * len(grid)) for temperature in temperatures] if stable else []
                rows.append({"label": f"{label}-q{mesh}", "supercell": size, "mesh": mesh,
                             "displacement_A": delta, "min_frequency_THz": float(frequencies.min()),
                             "probe_frequencies_THz": probe.tolist(), "free_energy_eV_atom": free})
    failures = compare(rows, specification.get("free_energy_tolerance_eV_atom", 0.001),
                       specification.get("frequency_tolerance_THz", 0.1))
    selected = max(rows, key=lambda row: (np.prod(row["supercell"]), row["mesh"], -row["displacement_A"]))
    selected_size = tuple(selected["supercell"])
    selected_phonons = Phonons(atoms, atoms.calc, supercell=selected_size,
        delta=selected["displacement_A"], name=str(out / f"{'x'.join(map(str, selected_size))}-d{selected['displacement_A']}"))
    selected_phonons.read(acoustic=True)
    hessian_path = out / "harmonic-hessian.npz"
    hessian = np.asarray(selected_phonons.C_N).sum(axis=0)
    np.savez(hessian_path, hessian_eV_A2=hessian)
    mesh = selected["mesh"]
    coordinates = (np.arange(mesh) + 0.5) / mesh
    coordinates -= np.round(coordinates)
    grid = np.array(np.meshgrid(coordinates, coordinates, coordinates)).reshape(3, -1).T
    spectrum = np.asarray(selected_phonons.band_structure(grid, verbose=False)).ravel() / 4.135667696e-15
    symbols = atoms.get_chemical_symbols()
    result = {"schema": "studio.phonon_convergence.v1", "passed": not failures,
              "composition": {symbol: symbols.count(symbol) / len(symbols) for symbol in sorted(set(symbols))},
              "model": model_hash(config), "structure_sha256": hashlib.sha256(Path(specification["structure"]).read_bytes()).hexdigest(),
              "specification": specification, "max_residual_force_eV_A": max_force,
              "static_energy_eV_atom": static_energy,
              "volume_A3_per_atom": float(atoms.get_volume()) / len(atoms),
              "harmonic_reference": {"hessian": str(hessian_path.resolve()),
                                     "hessian_sha256": hashlib.sha256(hessian_path.read_bytes()).hexdigest(),
                                     "units": "eV/A2", "scope": "Gamma Hessian of the supplied reference cell"},
              "thermodynamic_spectrum": {"frequencies_hz": spectrum.tolist(),
                                         "normalization_atoms": len(atoms) * len(grid)},
              "rows": rows, "failures": failures,
              "scope": "harmonic, fixed magnetic configuration; no high-temperature validity established",
              "missing_free_energy_terms": ["explicit anharmonicity", "magnetic disorder", "electronic excitations"],
              "phase_stability_assessable": False}
    (out / "phonon-convergence.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--mlip-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    results = []
    for entry in plan["structures"]:
        name = entry["name"]
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("structure names must be single directory names")
        entry = {**entry, "structure": str((args.plan.parent / entry["structure"]).resolve())}
        results.append(study(entry, args.mlip_config, args.out / name))
    if not results:
        raise ValueError("phonon study plan has no structures")
    return 0 if all(result["passed"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())