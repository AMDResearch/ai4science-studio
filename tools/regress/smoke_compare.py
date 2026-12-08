#!/usr/bin/env python3
"""S13 comparer: judge a k4 128-atom GPU smoke job against the validated 2026-12-04 k4 output.

usage: smoke_compare.py NEW_PW_OUT REF_PW_OUT [--err NEW_PW_ERR] [--tol 1e-4]
Checks (prints PASS/FAIL per criterion, exit 1 if any fails):
  JOB DONE present; `K-points division: npool = 8`; `Number of MPI processes: 8`; no ibv_reg_mr / UCX ERROR in pw.out/pw.err;
  iteration-1 `total energy` and `estimated scf accuracy` within --tol Ry of the same lines in the reference (iteration 1 does not
  depend on conv_thr or electron_maxstep). The 3-iteration probe is EXPECTED to stop with "convergence NOT achieved after 3 iterations" after
  `JOB DONE`, so the Slurm state is expected to be FAILED with exit 1 (lux_pw_ok refuses the unconverged mesh): with --state/--exit these are
  judged here (default expectation FAILED / 1:0; pass --state COMPLETED --exit 0:0 for a converging run). The srun argv is judged by the caller.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

NUM = r"([-+]?\d+\.\d+(?:[eEdD][-+]?\d+)?)"


def first_iter(text: str) -> tuple[float | None, float | None]:
    e = re.search(r"^\s*total energy\s*=\s*" + NUM + r"\s*Ry", text, re.M)
    a = re.search(r"^\s*estimated scf accuracy\s*<\s*" + NUM + r"\s*Ry", text, re.M)
    f = lambda m: float(m.group(1).replace("d", "e").replace("D", "e")) if m else None
    return f(e), f(a)


def judge(new: str, ref: str, err: str = "", tol: float = 1e-4, state: str = "", exit_code: str = "",
          expect_state: str = "FAILED", expect_exit: str = "1:0") -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []
    if state:
        out.append((f"Slurm state {expect_state}", state.split()[0] == expect_state, f"state={state}"))
        out.append((f"Slurm exit code {expect_exit}", exit_code == expect_exit, f"exit={exit_code}"))
    if state and expect_state == "FAILED":
        out.append(("probe ended with 'convergence NOT achieved' (expected for electron_maxstep=3)",
                    bool(re.search(r"convergence NOT achieved after\s+\d+\s+iterations", new)), ""))
    out.append(("JOB DONE printed", "JOB DONE" in new, ""))
    out.append(("K-points division npool = 8", bool(re.search(r"K-points division:\s*npool\s*=\s*8\b", new)), ""))
    out.append(("8 MPI ranks", bool(re.search(r"Number of MPI processes:\s*8\b", new)), ""))
    bad = re.findall(r"ibv_reg_mr|UCX\s+ERROR", new + "\n" + err)
    out.append(("no ibv_reg_mr / UCX ERROR", not bad, f"{len(bad)} hit(s)" if bad else ""))
    (en, an), (er, ar) = first_iter(new), first_iter(ref)
    for name, a, b in (("iteration-1 total energy", en, er), ("iteration-1 estimated scf accuracy", an, ar)):
        if a is None or b is None:
            out.append((name, False, f"missing (new={a}, ref={b})"))
        else:
            out.append((name, abs(a - b) <= tol, f"new={a:.8f} ref={b:.8f} diff={a - b:+.2e} (tol {tol:g} Ry)"))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("new")
    p.add_argument("ref")
    p.add_argument("--err", default="")
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--state", default="", help="Slurm State from sacct (optional)")
    p.add_argument("--exit", dest="exit_code", default="", help="Slurm ExitCode from sacct, e.g. 1:0")
    p.add_argument("--expect-state", default="FAILED")
    p.add_argument("--expect-exit", default="1:0")
    a = p.parse_args(argv)
    err = Path(a.err).read_text(errors="replace") if a.err and Path(a.err).exists() else ""
    res = judge(Path(a.new).read_text(errors="replace"), Path(a.ref).read_text(errors="replace"), err, a.tol,
                a.state, a.exit_code, a.expect_state, a.expect_exit)
    for name, ok, note in res:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {note}".rstrip())
    return 0 if all(ok for _, ok, _ in res) else 1


if __name__ == "__main__":
    sys.exit(main())
