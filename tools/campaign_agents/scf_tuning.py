"""SCF-tuning agent: mixing_beta and mixing_ndim for the shortest time to a converged SCF at conv_thr 1e-9.

conv_thr is fixed at 1.0e-9 and is checked in every trial input. A trial is valid only if pw.x reports convergence;
one non-converged frame disqualifies a setting. The converged energy and forces must agree with the baseline setting
within the acceptance tolerances (a different value means a different SCF solution, e.g. a magnetic state: rejected
and reported). electron_maxstep is set from the measured iterations, never searched. Groups (t054, t128) are tuned
separately; the 1,024-atom cell is never searched (one check run, under its own approval).

  plan / submit / collect / best   (submit needs OUTPUT_DIR/agents/approvals/scf_tuning.yaml)
"""
from __future__ import annotations

import json
import os
import math
import re
import shlex
import statistics
import subprocess
from pathlib import Path

import yaml

from . import approvals, lessons, search
from .agent_log import AgentLog

MONITORS = ["pw.x convergence at conv_thr 1e-9 per frame", "wall time and SCF iterations per frame",
            "total energy and forces vs the baseline setting", "approved node-hours and the ledger"]

SCOPE = "scf_tuning"
CONV_THR = 1.0e-9
_NUM = r"[-+]?\d*\.?\d+(?:[eEdD][-+]?\d+)?"
RE_CONV_THR = re.compile(rf"^\s*conv_thr\s*=\s*({_NUM})", re.I | re.M)
RE_ELECTRONS = re.compile(r"(&ELECTRONS\b)(.*?)(^\s*/\s*$)", re.I | re.S | re.M)
RE_TOTAL = re.compile(rf"^!\s+total energy\s+=\s+({_NUM})\s+Ry", re.M)
RE_ITER = re.compile(r"convergence has been achieved in\s+(\d+)\s+iterations")
RE_WALL = re.compile(r"PWSCF\s+:.*?CPU\s+(?:(\d+)h\s*)?(?:(\d+)m\s*)?([\d.]+)s\s+WALL")
RE_NAT = re.compile(r"number of atoms/cell\s*=\s*(\d+)")


def _f(text: str) -> float:
    return float(text.replace("d", "e").replace("D", "e"))


def render_trial(pw_in: str, config: dict, maxstep: int) -> str:
    """Copy of pw_in with only mixing_beta, mixing_ndim and electron_maxstep set. Refuses any conv_thr but 1e-9."""
    found = RE_CONV_THR.findall(pw_in)
    if len(found) != 1 or not math.isclose(_f(found[0]), CONV_THR, rel_tol=1e-12):
        raise ValueError(f"pw.in must set conv_thr = 1.0d-9 exactly once (found {found})")
    match = RE_ELECTRONS.search(pw_in)
    if not match:
        raise ValueError("pw.in has no &ELECTRONS namelist")
    body = re.sub(r"^\s*(mixing_beta|mixing_ndim|electron_maxstep)\s*=.*$\n?", "", match.group(2), flags=re.I | re.M)
    body = body.rstrip("\n") + "\n" + (
        f"  mixing_beta = {config['mixing_beta']:.6g}\n  mixing_ndim = {int(config['mixing_ndim'])}\n"
        f"  electron_maxstep = {int(maxstep)}\n"
    )
    out = pw_in[:match.start(2)] + body + pw_in[match.end(2):]
    assert len(RE_CONV_THR.findall(out)) == 1 and math.isclose(_f(RE_CONV_THR.findall(out)[0]), CONV_THR)
    return out


def parse_pw_out(text: str) -> dict:
    converged = "convergence has been achieved" in text and "JOB DONE" in text and "convergence NOT achieved" not in text
    energies = RE_TOTAL.findall(text)
    iters = RE_ITER.findall(text)
    wall = RE_WALL.findall(text)
    nat = RE_NAT.search(text)
    wall_s = None
    if wall:
        h, m, s = wall[-1]
        wall_s = int(h or 0) * 3600 + int(m or 0) * 60 + float(s)
    forces = [list(map(_f, f)) for f in re.findall(rf"atom\s+\d+\s+type\s+\d+\s+force =\s+({_NUM})\s+({_NUM})\s+({_NUM})", text)]
    return {
        "converged": converged,
        "total_energy_ry": _f(energies[-1]) if energies else None,
        "iterations": int(iters[-1]) if iters else None,
        "wall_s": wall_s,
        "n_atoms": int(nat.group(1)) if nat else None,
        "forces": forces,
    }


class SCFTuning:
    def __init__(self, campaign_dir: Path, output_dir: Path):
        cfg_path = campaign_dir / "config" / "scf-tuning-lux.yaml"
        self.space = search.load_space(cfg_path)
        if not math.isclose(float(self.space.fixed.get("conv_thr", 0)), CONV_THR):
            raise ValueError(f"{cfg_path}: fixed conv_thr must be 1.0e-9")
        self.cfg = yaml.safe_load(cfg_path.read_text())
        self.root = output_dir / "scf-tuning"
        self.output_dir = output_dir
        self.campaign_dir = campaign_dir

    def trials(self, group: str) -> search.Trials:
        return search.Trials(self.root / group / "trials.jsonl")

    def frames(self, group: str) -> list[Path]:
        frames = [Path(p) for p in self.cfg["groups"][group]["frames"]]
        if not frames:
            raise ValueError(f"scf-tuning-lux.yaml: group {group} has no frames (list prepared pw.in files)")
        return frames

    def next_batch(self, group: str, *, campaign_data: dict | None, use_llm: bool, n: int = 4) -> list[dict]:
        trials = self.trials(group)
        if not trials.all():
            return [{"config": self.space.default(), "reason": "baseline (current campaign setting)"}] + [
                {"config": c, "reason": "space-filling start"} for c in self.space.space_filling(n - 1, 0)
            ]
        if use_llm and campaign_data is not None:
            try:
                good = [p for p in search.llm_batch(
                    self.space, trials, campaign_data=campaign_data, role="scf_tuning", n=n,
                    earlier=lessons.earlier_trials(self.root.parent, f"scf-tuning/{group}/trials.jsonl"),
                    objective=f"minimise median wall time to a converged SCF at conv_thr 1e-9 for group {group}; "
                              "every frame must converge and match the baseline energy and forces") if "config" in p]
                if good:
                    return good
            except Exception as exc:  # noqa: BLE001
                print(f"SCF tuning: LLM proposal failed ({type(exc).__name__}: {exc}); using a space-filling batch")
        fresh = [c for c in self.space.space_filling(4 * n, len(trials.all())) if not trials.seen(c)]
        return [{"config": c, "reason": "space-filling (no LLM proposal)"} for c in fresh[:n]]

    def submit(self, group: str, batch: list[dict], *, dry_run: bool, engine_root: Path) -> list[str]:
        auth = approvals.Authority(self.output_dir)
        appr = auth.resolve(SCOPE)
        g = self.cfg["groups"][group]
        hours = _hours(g["walltime"]) * int(g["nodes"])
        trials = self.trials(group)
        job = self.campaign_dir / "deployments-lux" / "campaigns" / "scf-tuning" / "scf_trial_job.sbatch"
        maxstep = int(self.cfg["maxstep"]["ceiling"])  # search runs never stop early on the limit
        jobs = []
        for item in batch:
            tid = trials.next_id()
            tdir = self.root / group / f"trial-{tid}"
            for i, frame in enumerate(self.frames(group)):
                fdir = tdir / f"frame-{i}"
                fdir.mkdir(parents=True, exist_ok=True)
                (fdir / "pw.in").write_text(render_trial(frame.read_text(), item["config"], maxstep))
            cmd = ["sbatch", "--parsable", "-A", appr.account, "-p", os.environ.get("PARTITION", "batch"), "-N", str(g["nodes"]), "-t", g["walltime"],
                   f"--gpus-per-node={os.environ.get('GPUS_PER_NODE', '8')}",
                   "-J", f"{os.environ.get('SLURM_JOB_PREFIX', 'walloy')}-scf-{group}-{tid}", "-o", str(tdir / "%x-%j.out"), "-e", str(tdir / "%x-%j.err"),
                   "--export", f"ALL,PROJECT_ROOT={engine_root},LUX_DIR={self.campaign_dir / 'deployments-lux'},"
                               f"TRIAL_DIR={tdir},NPOOL={g['npool']}", str(job)]
            if dry_run:
                print("would run:", " ".join(shlex.quote(c) for c in cmd))
                continue
            auth.reserve(SCOPE, f"scf-{group}-{tid}", hours)
            job_id = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip().split(";")[0]
            trials.add({"trial": tid, "config": item["config"], "reason": item["reason"], "status": "submitted", "job": job_id})
            jobs.append(job_id)
        return jobs

    def collect(self, group: str) -> int:
        trials, n = self.trials(group), 0
        for row in trials.all():
            if row.get("status") != "submitted":
                continue
            tdir = self.root / group / f"trial-{row['trial']}"
            outs = sorted(tdir.glob("frame-*/pw.out"))
            if len(outs) != len(self.frames(group)) or not all("JOB DONE" in o.read_text(errors="replace") or
                                                                "convergence NOT achieved" in o.read_text(errors="replace")
                                                                for o in outs):
                continue
            per_frame = [parse_pw_out(o.read_text(errors="replace")) for o in outs]
            trials.add({"trial": row["trial"], "status": "done", "metrics": {
                "all_converged": all(f["converged"] for f in per_frame),
                "median_wall_s": statistics.median(f["wall_s"] for f in per_frame if f["wall_s"] is not None)
                if any(f["wall_s"] for f in per_frame) else None,
                "max_iterations": max((f["iterations"] or 0) for f in per_frame),
                "frames": [{k: f[k] for k in ("converged", "total_energy_ry", "iterations", "wall_s", "n_atoms")}
                           for f in per_frame],
                "forces": [f["forces"] for f in per_frame],
            }})
            lessons.record(self.root.parent, "scf_tuning", "trial", group=group, config=row.get("config"),
                           outcome="converged" if all(f["converged"] for f in per_frame) else "not_converged",
                           max_iterations=max((f["iterations"] or 0) for f in per_frame))
            n += 1
        return n

    def best(self, group: str) -> dict | None:
        acc = self.cfg["acceptance"]
        done = [r for r in self.trials(group).all() if r.get("status") == "done"]
        baseline = next((r for r in done if r["config"] == self.space.default()), None)
        if baseline is None or not baseline["metrics"]["all_converged"]:
            return {"group": group, "verdict": "no converged baseline yet; nothing is changed"}
        rows = []
        for r in done:
            m = r["metrics"]
            reasons = []
            if not m["all_converged"]:
                reasons.append("a frame did not converge")
            else:
                for f, fb, forces, forces_b in zip(m["frames"], baseline["metrics"]["frames"], m["forces"],
                                                   baseline["metrics"]["forces"]):
                    de = abs(f["total_energy_ry"] - fb["total_energy_ry"]) / max(f["n_atoms"] or 1, 1)
                    if de > acc["energy_tol_ry_per_atom"]:
                        reasons.append(f"energy differs from the baseline by {de:.2e} Ry/atom (different SCF state?)")
                    df = max((abs(a - b) for fa, fbb in zip(forces, forces_b) for a, b in zip(fa, fbb)), default=0.0)
                    if df > acc["force_tol_ry_per_bohr"]:
                        reasons.append(f"forces differ from the baseline by {df:.2e} Ry/bohr")
            rows.append({"trial": r["trial"], "config": r["config"], "median_wall_s": m["median_wall_s"],
                         "max_iterations": m["max_iterations"], "accepted": not reasons, "rejected_because": reasons})
        ok = sorted((r for r in rows if r["accepted"] and r["median_wall_s"]), key=lambda r: r["median_wall_s"])
        base_wall = baseline["metrics"]["median_wall_s"]
        winner = ok[0] if ok else None
        adopt = bool(winner and winner["config"] != baseline["config"] and base_wall
                     and winner["median_wall_s"] <= (1 - acc["min_speedup"]) * base_wall)
        chosen = winner if adopt else next(r for r in rows if r["trial"] == baseline["trial"])
        ms = self.cfg["maxstep"]
        maxstep = int(min(ms["ceiling"], max(ms["floor"], math.ceil(ms["margin"] * chosen["max_iterations"]))))
        record = {"group": group, "conv_thr": CONV_THR, "baseline": baseline["config"], "baseline_wall_s": base_wall,
                  "adopt": adopt, "recommended": {**chosen["config"], "electron_maxstep": maxstep},
                  "trials": rows, "note": "a person signs off before the recommendation is applied"}
        (self.root / group).mkdir(parents=True, exist_ok=True)
        (self.root / group / "best.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        AgentLog(self.output_dir, "scf_tuning", MONITORS, campaign_dir=self.campaign_dir).write(
            len({r.get("job") for r in self.trials(group).all() if r.get("job")}) or 1, label=group,
            subject=f"group {group}", observations={
                "conv_thr": CONV_THR, "baseline": baseline["config"], "baseline_median_wall_s": base_wall,
                "trials": [{k: r[k] for k in ("config", "median_wall_s", "max_iterations", "accepted", "rejected_because")}
                           for r in rows]},
            decision=f"recommend {record['recommended']}" + (" (faster setting)" if adopt else " (keep the baseline)"),
            reason=(f"converged on every frame, same energy and forces, median wall {winner['median_wall_s']:.0f} s vs "
                    f"{base_wall:.0f} s" if adopt else
                    f"no accepted setting is at least {acc['min_speedup']:.0%} faster than the baseline")
            + f"; electron_maxstep = {ms['margin']} x worst iterations ({chosen['max_iterations']})",
            rules=[{"rule": "conv_thr fixed", "threshold": CONV_THR, "observed": CONV_THR, "passed": True},
                   {"rule": "every frame converged", "threshold": "all frames",
                    "observed": f"{sum(r['accepted'] for r in rows)} of {len(rows)} settings accepted", "passed": bool(ok)},
                   {"rule": "energy per atom vs baseline (Ry/atom)", "threshold": acc["energy_tol_ry_per_atom"],
                    "observed": "see rejected_because", "passed": True},
                   {"rule": "force vs baseline (Ry/bohr)", "threshold": acc["force_tol_ry_per_bohr"],
                    "observed": "see rejected_because", "passed": True},
                   {"rule": "speed-up over the baseline", "threshold": acc["min_speedup"],
                    "observed": (1 - winner["median_wall_s"] / base_wall) if winner and base_wall else None,
                    "passed": adopt}],
            alternatives=["adopt the faster setting", "keep the baseline"],
            inputs=[self.root / group / "trials.jsonl"], actions=[f"wrote {self.root / group / 'best.json'}"],
            pillars=["P2", "S1", "S3", "S11"])
        return record


def _hours(walltime: str) -> float:
    h, m, s = (list(map(int, walltime.split(":"))) + [0, 0])[:3]
    return h + m / 60 + s / 3600
