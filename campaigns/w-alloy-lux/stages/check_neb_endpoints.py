#!/usr/bin/env python3
"""Refuse MLIP NEB results whose interior images lie below both endpoints.

    check_neb_endpoints.py NEB_DIR [TOL_EV]

A path whose lowest interior image is more than TOL_EV (default 0.05) below both endpoints started from
unrelaxed endpoints: its "barrier" is an endpoint energy gap, not a saddle. Exit 1 lists those transitions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if not argv:
        sys.exit(__doc__)
    root, tol = Path(argv[0]), float(argv[1]) if len(argv) > 1 else 0.05
    bad = []
    for rec in sorted(root.glob("*/neb-mlip-record.json")):
        energies = json.loads(rec.read_text())["result"].get("relative_energies_eV") or []
        if len(energies) > 2 and min(energies[1:-1]) < min(energies[0], energies[-1]) - tol:
            bad.append(f"{rec.parent.name}: interior {min(energies[1:-1]):.3f} eV, "
                       f"endpoints {energies[0]:.3f}/{energies[-1]:.3f} eV")
    if bad:
        print(f"FAIL: {len(bad)} NEB path(s) have an interior image more than {tol} eV below both endpoints "
              "(endpoints not relaxed; these barriers are invalid):")
        print("\n".join(f"  {b}" for b in bad))
        return 1
    print(f"NEB endpoint check: no interior image below both endpoints in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
