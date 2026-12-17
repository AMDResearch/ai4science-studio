#!/usr/bin/env python3
"""Run one pw.x input in checkpoint segments with the engine's QE checkpoint module (#143/#148).

    qe_segments.py --work DIR --policy config/qe-checkpoint-lux.yaml -- <launch command ...>

The launch command reads ``DIR/pw.in``; this driver sends its stdout to ``DIR/pw.out`` and its
stderr to ``DIR/pw.err``. For every segment it:
  1. calls ``qe_checkpoint.prepare``. That refuses an input changed since the recorded segments,
     sets ``max_seconds`` and adds the restart keys when there is saved state;
  2. runs the launch command;
  3. calls ``qe_checkpoint.finish``, then ``relaunch_in_place``, which starts the next segment in
     the same job when pw.x stopped at ``segment_sec``.
The job end comes from ``SLURM_JOB_END_TIME`` (Unix seconds); the sbatch exports it.

Success is judged from pw.out, as the Lux launcher's exit code is not reliable:
converged + ``JOB DONE`` + no error banner. The real exit code is kept in ``qe_segments.jsonl``.

Exit codes: 0 done; 75 stopped at the job end or timed out (resumable, so resubmit the same DIR);
1 failed; 2 refused by the checkpoint module (changed input, max_segments, too little time).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml
from matsim_agents.backends.dft import qe_checkpoint as qc

RESUMABLE = 75
_ERR = re.compile(r"convergence NOT achieved|Error in routine|%%%%%%%%%%")


def pw_ok(text: str) -> bool:
    """Same test as lux_pw_ok in deployments-lux/setup/lux-qe-env.sh."""
    return (
        "convergence has been achieved" in text and "JOB DONE" in text and not _ERR.search(text)
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--input", default="pw.in")
    ap.add_argument("--policy", required=True, type=Path, help="YAML with a checkpoint: block")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- launch command")
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("give the launch command after --")
    cfg = qc.QECheckpointConfig(**(yaml.safe_load(a.policy.read_text()) or {})["checkpoint"])
    if not cfg.enabled:
        ap.error(f"{a.policy}: checkpoint.enabled is false; run pw.x directly instead")
    work = a.work.resolve()
    log = work / "qe_segments.jsonl"
    inp = work / a.input
    source = work / f"{a.input}.source"  # the input as rendered, before any managed key
    if not source.exists():
        source.write_text(inp.read_text())
    while True:
        # prepare() needs the input exactly as rendered. After a stop at the job end pw.in still
        # holds max_seconds and the restart keys, so put the source back, but only when pw.in is
        # the driver's own last rendering. An edited pw.in is left alone and prepare() refuses it.
        state = qc.load_state(work)
        if state and state["segments"]:
            as_run = state["segments"][-1].get("input_sha256_as_run")
            if hashlib.sha256(inp.read_bytes()).hexdigest() == as_run:
                inp.write_text(source.read_text())
        try:
            plan = qc.prepare(work, inp, cfg, timeout_sec=None)
        except qc.CheckpointError as exc:
            print(f"[qe-segments] REFUSED: {exc}", file=sys.stderr)
            return 2
        err = work / "pw.err"
        if err.exists():
            err.rename(work / f"pw.err.seg{plan.segment - 1:02d}")
        print(f"[qe-segments] segment {plan.segment} restart={plan.restart} "
              f"max_seconds={plan.max_seconds} capped={plan.capped}", flush=True)
        with (work / plan.stdout_name).open("w") as out, err.open("w") as fe:
            rc = subprocess.call(cmd, cwd=work, stdout=out, stderr=fe)
        text = (work / plan.stdout_name).read_text(errors="replace")
        ok = pw_ok(text)
        # finish() wants rc 0 for "done"; Lux srun exit codes are not reliable, pw.out decides.
        status = qc.finish(plan, 0 if ok else (rc or 1), job_done=ok)
        with log.open("a") as fh:
            fh.write(json.dumps({"segment": plan.segment, "launcher_rc": rc, "status": status,
                                 "pw_ok": ok, "time": time.time()}) + "\n")
        print(f"[qe-segments] {qc.status_note(plan, status)} (launcher rc {rc})", flush=True)
        if status == "done":
            return 0
        if qc.relaunch_in_place(plan, status):
            continue
        return RESUMABLE if status in ("stopped", "timeout") else 1


if __name__ == "__main__":
    sys.exit(main())
