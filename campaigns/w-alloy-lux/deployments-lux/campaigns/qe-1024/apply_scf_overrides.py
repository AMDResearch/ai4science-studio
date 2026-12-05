#!/usr/bin/env python3
"""Patch SCF controls in the &ELECTRONS namelist of generated pw.x inputs (stdlib only).

Why: `QEControls` in the W-alloy campaign config exposes mixing_beta and conv_thr_ry but not
mixing_ndim or electron_maxstep, and the Lux E3-QE work found those necessary on large metallic
cells with the GPU pw.x (beta 0.1 + ndim 12 converged BCC 128-atom frames where beta 0.3 diverged or
stalled). This tool applies such overrides AFTER `prepare_campaign` / `qe_kpoint_convergence.py
prepare`, on the login node, so the change is explicit and recorded (new input sha256 is written to
`<input>.overrides.json`). It never touches physics keys (cutoffs, k-points, pseudopotentials).

Profiles (`--profile`):
  lux-large-metal   mixing_beta=0.1, mixing_ndim=12, electron_maxstep=150
  none              only the explicit --set values

Examples (nothing here runs pw.x):
  apply_scf_overrides.py runs/campaigns/wtacrvhfmo-kconv                      # dirs searched for pw.in
  apply_scf_overrides.py --set electron_maxstep=3 --copy-to probe DIR          # 3-iteration timing probe
  apply_scf_overrides.py --dry-run DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

PROFILES = {
    "lux-large-metal": {"mixing_beta": "0.1", "mixing_ndim": "12", "electron_maxstep": "150"},
    "none": {},
}
# Keys that change the physics or the pseudopotential set must never be edited here.
FORBIDDEN = {
    "ecutwfc", "ecutrho", "nat", "ntyp", "occupations", "smearing", "degauss", "nspin",
    "input_dft", "calculation", "starting_magnetization", "vdw_corr", "nosym", "noinv",
}
_BLOCK = re.compile(r"(?P<head>^\s*&ELECTRONS\b[^\n]*\n)(?P<body>.*?)(?P<tail>^\s*/\s*$)", re.M | re.S)


def _set_key(body: str, key: str, value: str) -> str:
    pat = re.compile(rf"^(\s*){re.escape(key)}\s*=.*$", re.M | re.I)
    if pat.search(body):
        return pat.sub(lambda m: f"{m.group(1)}{key} = {value}", body, count=1)
    return body + f"   {key} = {value}\n"


def patch_text(text: str, values: dict[str, str]) -> str:
    m = _BLOCK.search(text)
    if m is None:
        raise ValueError("no &ELECTRONS namelist found")
    body = m.group("body")
    for k, v in values.items():
        body = _set_key(body, k, v)
    return text[: m.start("body")] + body + text[m.end("body") :]


def _inputs(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    for p in paths:
        if p.is_dir():
            found += sorted(p.rglob("pw.in"))
        elif p.is_file():
            found.append(p)
        else:
            raise SystemExit(f"not found: {p}")
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="lux-large-metal")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--copy-to", type=Path, help="write patched copies under this dir instead of in place")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    values = dict(PROFILES[args.profile])
    for item in args.set:
        k, _, v = item.partition("=")
        if not v:
            raise SystemExit(f"--set needs KEY=VALUE, got {item!r}")
        values[k.strip().lower()] = v.strip()
    bad = sorted(set(values) & FORBIDDEN)
    if bad:
        raise SystemExit(f"refusing to edit physics keys: {bad}")

    files = _inputs(args.paths)
    if not files:
        raise SystemExit("no pw.in found")
    for src in files:
        text = src.read_text()
        new = patch_text(text, values)
        dst = src
        if args.copy_to:
            root = args.paths[0] if args.paths[0].is_dir() else args.paths[0].parent
            dst = args.copy_to / src.relative_to(root)
        print(f"{'would patch' if args.dry_run else 'patch'} {src} -> {dst}  {values}")
        if args.dry_run:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if args.copy_to:
            for extra in src.parent.glob("*.extxyz"):
                shutil.copy2(extra, dst.parent / extra.name)
        dst.write_text(new)
        record = {
            "overrides": values,
            "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "patched_sha256": hashlib.sha256(new.encode()).hexdigest(),
        }
        Path(f"{dst}.overrides.json").write_text(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
