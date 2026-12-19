#!/usr/bin/env python3
"""Namelist-normalised, numeric comparison of Quantum ESPRESSO ``pw.in`` files (S5 part b).

Why: byte equality to the validated 2026-12-04 inputs is impossible by construction. matsim-agents writes
``mixing_beta = 1.00000000d-01`` where the old ``sed`` left ``0.1`` (formatting only); the sha256 of the validated k4/k6 inputs
therefore differs from regenerated ones. This tool parses ``key = value`` lines, reads Fortran numbers (``d``/``e`` exponents),
ignores whitespace and ``pseudo_dir`` (a path), and compares everything else line by line (cards, species, positions, K_POINTS).
Moved out of volatile /tmp/scfp/semcmp.py (which compared 18 of 18 equal on 2026-12-05).

usage:
  pwin_compare.py A.in B.in [--ignore KEY ...]            compare two files (exit 1 on a difference)
  pwin_compare.py --header FILE                            print the readable namelist/K_POINTS header (golden form)
  pwin_compare.py --against-previous OLD_RUN_DIR KCONV_DIR FULL_DIR [--ignore KEY ...]
                                                           compare freshly generated inputs with the previous run's inputs:
                                                           OLD/kconv-lux/k{4,6,8}/pw.in and OLD/campaign-inputs/<calc>/pw.in
                                                           (NEB entries have no pw.in and are skipped).
  ... --expected-delta-file F --pin SHA                    EXPECTED DELTA (stricter than --ignore): F has `pin=<40-char sha>` and lines
                                                           `KEY=OLD:NEW`. When --pin equals that pin, EVERY compared pair must differ
                                                           in exactly those keys with exactly those old/new values (nothing more, nothing
                                                           less; a missing delta fails). For any other pin the file is inert, so the delta
                                                           expires when the pin moves and any difference fails again.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

KEYVAL = re.compile(r"^\s*([A-Za-z_][A-Za-z_0-9()]*)\s*=\s*(\S.*?)\s*$")
ALWAYS_IGNORED = {"pseudo_dir"}  # a path, not physics; pw.in embeds the pseudo directory of the machine that generated it


def _canon_value(v: str) -> str:
    try:
        return repr(float(v.replace("d", "e").replace("D", "e")))
    except ValueError:
        return v


def normalise(text: str, ignore: set[str] | frozenset[str] = frozenset()) -> list:
    """Return a list of ('key', value) for namelist lines and whitespace-collapsed text for every other line."""
    skip = ALWAYS_IGNORED | set(ignore)
    out: list = []
    for line in text.splitlines():
        m = KEYVAL.match(line)
        if m:
            key, val = m.groups()
            if key in skip:
                continue
            out.append((key, _canon_value(val)))
        else:
            collapsed = " ".join(line.split())
            if collapsed:
                out.append(collapsed)
    return out


def differences(a: str, b: str, ignore: set[str] | frozenset[str] = frozenset()) -> list[str]:
    na, nb = normalise(a, ignore), normalise(b, ignore)
    diffs: list[str] = []
    da = {x[0]: x[1] for x in na if isinstance(x, tuple)}
    db = {x[0]: x[1] for x in nb if isinstance(x, tuple)}
    for k in sorted(set(da) | set(db)):
        if da.get(k) != db.get(k):
            diffs.append(f"{k}: {da.get(k, '<absent>')} -> {db.get(k, '<absent>')}")
    ta = [x for x in na if not isinstance(x, tuple)]
    tb = [x for x in nb if not isinstance(x, tuple)]
    if ta != tb:
        n = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        diffs.append(f"cards differ (first at non-namelist line {n}: {ta[n] if n < len(ta) else '<end>'!r} -> {tb[n] if n < len(tb) else '<end>'!r}; {len(ta)} vs {len(tb)} lines)")
    return diffs


def header(text: str) -> str:
    """Readable golden form: namelists, species, K_POINTS; positions and cell elided to a line count + the cell card."""
    lines = text.splitlines()
    out: list[str] = []
    in_pos = False
    npos = 0
    for line in lines:
        if line.startswith("ATOMIC_POSITIONS"):
            in_pos, npos = True, 0
            out.append(line.rstrip())
            continue
        if in_pos:
            if line.strip() and not re.match(r"^[A-Z_]+( |$)", line):
                npos += 1
                continue
            in_pos = False
            out.append(f"  ... {npos} atom lines (see structure sha256 in sha256.txt)")
        m = KEYVAL.match(line)
        if m and m.group(1) == "pseudo_dir":
            out.append("  pseudo_dir    = '<PSEUDO_DIR>'")
        else:
            out.append(line.rstrip())
    if in_pos:
        out.append(f"  ... {npos} atom lines (see structure sha256 in sha256.txt)")
    return "\n".join(out) + "\n"


def compare_files(a: Path, b: Path, ignore=frozenset()) -> list[str]:
    return differences(a.read_text(), b.read_text(), ignore)


def _canon_num(v: str) -> str:
    return _canon_value(v.strip())


def load_expected_delta(path: Path, pin: str | None) -> dict[str, str]:
    """Return {key: 'old -> new' in the form differences() prints} if the file's pin equals ``pin``, else {} (inert)."""
    file_pin = None
    delta: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        if k == "pin":
            file_pin = v.strip()
            continue
        old, sep, new = v.partition(":")
        if not sep:
            raise ValueError(f"bad expected-delta line (want KEY=OLD:NEW): {raw!r}")
        delta[k] = f"{k}: {_canon_num(old)} -> {_canon_num(new)}"
    if file_pin is None:
        raise ValueError(f"{path}: no pin=<sha> line")
    return delta if (pin is not None and pin == file_pin) else {}


def against_previous(old: Path, kconv: Path, full: Path, ignore, expected: dict[str, str] | None = None) -> int:
    expected = expected or {}
    want = sorted(expected.values())
    pairs = [(old / "kconv-lux" / f"k{k}" / "pw.in", kconv / f"k{k}" / "pw.in") for k in (4, 6, 8)]
    for d in sorted(full.glob("*/pw.in")):
        pairs.append((old / "campaign-inputs" / d.parent.name / "pw.in", d))
    bad = 0
    for a, b in pairs:
        if not a.exists():
            print(f"SKIP (previous input missing) {a}")
            continue
        diffs = compare_files(a, b, ignore)
        if expected:
            ok = sorted(diffs) == want
            bad += not ok
            print(("OK   " if ok else "DIFF ") + str(b.relative_to(b.parents[1])) + ("  (exactly the expected delta)" if ok else f"  (expected exactly: {want})"))
            if not ok:
                for d in diffs or ["<no difference: the expected delta is absent>"]:
                    print("      " + d)
            continue
        bad += bool(diffs)
        print(("OK   " if not diffs else "DIFF ") + str(b.relative_to(b.parents[1])))
        for d in diffs:
            print("      " + d)
    print(f"pairs {len(pairs)} differing {bad} (ignored keys: {sorted(ALWAYS_IGNORED | set(ignore))}; expected delta: {want or 'none'})")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*")
    p.add_argument("--ignore", action="append", default=[], metavar="KEY", help="namelist key to ignore (repeatable)")
    p.add_argument("--expected-delta-file", metavar="F")
    p.add_argument("--pin", metavar="SHA")
    p.add_argument("--header", action="store_true")
    p.add_argument("--against-previous", action="store_true")
    a = p.parse_args(argv)
    ign = frozenset(a.ignore)
    if a.header:
        sys.stdout.write(header(Path(a.paths[0]).read_text()))
        return 0
    if a.against_previous:
        old, kc, full = (Path(x) for x in a.paths)
        exp = load_expected_delta(Path(a.expected_delta_file), a.pin) if a.expected_delta_file else {}
        return against_previous(old, kc, full, ign, exp)
    if len(a.paths) != 2:
        p.error("need two files")
    diffs = compare_files(Path(a.paths[0]), Path(a.paths[1]), ign)
    print("\n".join(diffs) if diffs else "equal (normalised)")
    return 1 if diffs else 0


if __name__ == "__main__":
    raise SystemExit(main())
