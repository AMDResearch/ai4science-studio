#!/usr/bin/env python3
"""Write the six-element BCC target cell (extxyz) for the competing_phases stage.

    build_competing_target.py ALLOY_CONFIG OUT.extxyz [--cells N] [--a ANGSTROM] [--seed S]

Composition and lattice come from config/alloy-sro-six-element-lux.yaml (``species``, ``mc_composition``,
``lattice_parameter_A``). Site counts must be integers on the cell (``2 * N**3`` sites); anything else is refused.
The arrangement is a seeded random shuffle: NO short-range order. The SRO Monte Carlo result of alloy_sro_mc is not
used here, so the hull energy of the target is that of a random solid solution.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import yaml


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cells", type=int, default=4)
    p.add_argument("--a", type=float, default=None)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args(argv)
    from ase.build import bulk

    cfg = yaml.safe_load(a.config.read_text())
    sites = 2 * a.cells**3
    symbols: list[str] = []
    for species, x in zip(cfg["species"], cfg["mc_composition"], strict=True):
        count = round(x * sites)
        if abs(count - x * sites) > 1e-6:
            print(f"FAIL: {species}: {x * sites} is not an integer site count on {sites} sites", file=sys.stderr)
            return 2
        symbols += [species] * count
    if len(symbols) != sites:
        print(f"FAIL: composition sums to {len(symbols)} sites, cell has {sites}", file=sys.stderr)
        return 2
    random.Random(a.seed).shuffle(symbols)
    lattice = a.a if a.a else cfg["lattice_parameter_A"]
    atoms = bulk("W", "bcc", a=lattice, cubic=True).repeat(a.cells)
    atoms.set_chemical_symbols(symbols)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    atoms.write(a.out, format="extxyz")
    print(f"{a.out}: {len(atoms)} atoms, a={lattice} A, seed {a.seed}, random arrangement (no SRO)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
