#!/usr/bin/env python3
"""Vacancy-migration check of an MLIP in bcc W: one first-neighbour vacancy hop, climbing-image NEB.

    check_vacancy_migration.py --mlip-config mlip-eval.yaml --a A --out vacancy-migration.json
                               [--repeat 4] [--window LO HI] [--images 7]

The perfect cell is repeat^3 conventional bcc cells at the model's own a (fixed cell). Both endpoints are
relaxed to 0.02 eV/A with no force-growth abort. Fails (exit 1) when either endpoint relaxation does not
converge, when an interior image lies more than 0.05 eV below both endpoints (the vacancy is not a minimum
of the model, so no barrier exists), or when the barrier is outside --window (default 1.4-2.0 eV: PBE values
for W are about 1.6-1.8 eV). The window is a campaign decision, not engine physics.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def relax(atoms, fmax, steps):
    from ase.optimize import FIRE

    opt = FIRE(atoms, logfile=None, maxstep=0.05)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    return converged, float(np.linalg.norm(atoms.get_forces(), axis=1).max())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mlip-config", required=True, type=Path)
    ap.add_argument("--a", required=True, type=float, help="the model's relaxed bcc W lattice constant (A)")
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--images", type=int, default=7)
    ap.add_argument("--window", nargs=2, type=float, default=[1.4, 2.0], metavar=("LO", "HI"))
    ap.add_argument("--fmax", type=float, default=0.02)
    ap.add_argument("--neb-fmax", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)

    from ase.build import bulk
    from ase.mep import NEB
    from ase.optimize import FIRE

    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.config import load_mlip_config

    calc = make_mlip_calculator(load_mlip_config(a.mlip_config))
    perfect = bulk("W", "bcc", a=a.a, cubic=True).repeat((a.repeat,) * 3)
    # Hop: the atom nearest site 0 along <111>/2 moves into the vacancy left at site 0.
    d = perfect.get_distances(0, range(len(perfect)), mic=True)
    mover = int(np.argsort(d)[1])
    initial = perfect.copy()
    target = initial.positions[0].copy()
    del initial[0]
    mover -= 1
    final = initial.copy()
    final.positions[mover] = target

    out: dict = {"element": "W", "a_A": a.a, "n_sites": len(perfect), "window_eV": a.window,
                 "hop_distance_A": float(d[mover + 1])}
    ends = []
    for name, atoms in (("initial", initial), ("final", final)):
        atoms.calc = calc
        ok, f = relax(atoms, a.fmax, a.steps)
        out[f"{name}_relaxed"], out[f"{name}_max_force_eV_per_A"] = ok, f
        ends.append(atoms)
    if not (out["initial_relaxed"] and out["final_relaxed"]):
        out.update(passed=False, reason="endpoint relaxation did not converge")
        return _finish(out, a.out)

    images = [ends[0]] + [ends[0].copy() for _ in range(a.images - 2)] + [ends[1]]
    for img in images[1:-1]:
        img.calc = calc
    neb = NEB(images, climb=True, allow_shared_calculator=True)
    neb.interpolate(method="idpp", mic=True)
    out["neb_converged"] = bool(FIRE(neb, logfile=None, maxstep=0.05).run(fmax=a.neb_fmax, steps=a.steps))
    e = np.array([img.get_potential_energy() for img in images])
    rel = e - e[0]
    out["relative_energies_eV"] = [float(x) for x in rel]
    out["barrier_eV"] = float(rel.max())
    below = float(rel[1:-1].min() - min(rel[0], rel[-1]))
    if below < -0.05:
        out.update(passed=False, reason=f"an interior image lies {-below:.3f} eV below both endpoints: "
                                        "the vacancy is not a minimum of the model")
    elif not out["neb_converged"]:
        out.update(passed=False, reason="climbing-image NEB did not converge")
    elif not a.window[0] <= out["barrier_eV"] <= a.window[1]:
        out.update(passed=False, reason=f"barrier {out['barrier_eV']:.3f} eV outside {a.window} eV")
    else:
        out.update(passed=True, reason="barrier inside the window")
    return _finish(out, a.out)


def _finish(out: dict, path: Path) -> int:
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"vacancy migration: {'PASSED' if out['passed'] else 'FAILED'}: {out['reason']}"
          + (f" (barrier {out['barrier_eV']:.3f} eV)" if "barrier_eV" in out else ""))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
