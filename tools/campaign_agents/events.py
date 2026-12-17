"""Campaign evidence for the operations agent: one event log, per-job records, error signatures and a digest.

  agents/events.jsonl        every component's events, one schema (append-only, at the campaign root)
  agents/job-records.jsonl   each settled Slurm job: requested vs used node-hours, queue wait, run time, end state
  ops-digest.json            bounded hourly summary the operations agent reads instead of raw logs
The per-branch files (state.json, jobs.json, ledger.jsonl, stage logs) stay the source of truth; events index them.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from .jsonl import append_jsonl, read_jsonl

DIGEST_MAX_BYTES = 30_000
# Volatile parts (ids, paths, numbers) are removed so the same failure in ten branches is one signature.
_VOLATILE = [(re.compile(r"/[\w./-]+"), "<path>"), (re.compile(r"\b[0-9a-f]{7,40}\b"), "<hash>"),
             (re.compile(r"\b\d+(\.\d+)?\b"), "<n>"), (re.compile(r"\s+"), " ")]
_ERROR_LINE = re.compile(r"(error|fail|refused|traceback|exception|blocked|missing|not found|denied)", re.I)


def campaign_root(output_dir: Path) -> Path:
    """The campaign run directory: the parent holding hypotheses/, else output_dir itself."""
    root = Path(output_dir)
    for parent in [root, *root.parents]:
        if (parent / "hypotheses").is_dir():
            return parent
    return root


def _where(output_dir: Path) -> dict:
    parts = Path(output_dir).resolve().parts
    out = {}
    for i, p in enumerate(parts):
        if p.startswith("cycle-") and i + 1 < len(parts):
            out = {"cycle": int(p.split("-")[1]), "branch": parts[i + 1]}
    return out


def emit(output_dir: Path, kind: str, **fields) -> None:
    """Append one event; never raises (evidence must not break the campaign)."""
    try:
        row = {"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "kind": kind,
               **_where(output_dir), **{k: v for k, v in fields.items() if v is not None}}
        append_jsonl(campaign_root(output_dir) / "agents" / "events.jsonl", row)
    except Exception:  # noqa: BLE001
        pass


def signature(text: str) -> str | None:
    """A short, id-free signature of the first error-looking line of a log tail."""
    for line in reversed((text or "").strip().splitlines()[-40:]):
        if _ERROR_LINE.search(line):
            s = line.strip()
            for pat, rep in _VOLATILE:
                s = pat.sub(rep, s)
            return s[:160]
    return None


def job_record(output_dir: Path, sid: str, job_ids: list[str], *, reserved: float | None, declared: float | None,
               end_state: str, resubmits: int = 0) -> dict | None:
    """Requested vs used node-hours, queue wait and run time of a finished stage's Slurm jobs (one sacct call)."""
    ids = [str(j) for j in job_ids]
    if not ids:
        return None
    r = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(ids),
                        "--format=JobID,State,Submit,Start,End,ElapsedRaw,AllocNodes,Timelimit"],
                       capture_output=True, text=True, check=False)
    used = wait = run = 0.0
    states, n = Counter(), 0
    for line in r.stdout.splitlines():
        f = line.strip().split("|")
        if len(f) != 8:
            continue
        _, state, submit, start, _end, elapsed, nodes, _limit = f
        n += 1
        states[state.split(" ")[0]] += 1
        try:
            used += int(elapsed) * int(nodes) / 3600
            run = max(run, int(elapsed) / 3600)
            if start not in ("", "Unknown", "None"):
                wait = max(wait, (dt.datetime.fromisoformat(start) - dt.datetime.fromisoformat(submit)).total_seconds() / 3600)
        except ValueError:
            continue
    rec = {"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "stage": sid, **_where(output_dir),
           "job_ids": ids, "allocations": n, "states": dict(states), "end_state": end_state,
           "node_hours_reserved": reserved, "node_hours_declared": declared, "node_hours_used": round(used, 3),
           "queue_wait_h": round(wait, 3), "run_h": round(run, 3), "resubmits": resubmits}
    try:
        append_jsonl(campaign_root(output_dir) / "agents" / "job-records.jsonl", rec)
    except Exception:  # noqa: BLE001
        pass
    return rec


def _q(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))] if values else None


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.is_file() else None


def build_digest(root: Path, *, since_hours: float = 24.0) -> dict:
    """The bounded summary the operations agent reads; each section points to its source file."""
    root = Path(root)
    ev_path, jr_path = root / "agents" / "events.jsonl", root / "agents" / "job-records.jsonl"
    events, jobs = read_jsonl(ev_path), read_jsonl(jr_path)
    now = dt.datetime.now(dt.timezone.utc)
    cutoff = (now - dt.timedelta(hours=since_hours)).isoformat(timespec="seconds")
    # Failures before a recorded reset were fixed by it; they are no evidence about the current code.
    resets = [e["at"] for e in events if e.get("kind") == "campaign_reset" and e.get("at")]
    ledger_path = root / "agents" / "ledger.jsonl"
    resets += [e["at"] for e in read_jsonl(ledger_path)
               if e.get("kind") == "failure_window_reset" and e.get("at")]
    cutoff = max([cutoff, *resets])
    recent = [e for e in events if e.get("at", "") >= cutoff]
    current_jobs = [j for j in jobs if not j.get("at") or j["at"] >= cutoff]

    branches = {}
    for p in sorted(root.glob("hypotheses/cycle-*/H*/run/agents/state.json")):
        stages = json.loads(p.read_text()).get("stages", {})
        c = Counter(v.get("state") for v in stages.values())
        branches[f"{p.parts[-5]}/{p.parts[-4]}"] = {"states": dict(c), "done": c.get("done", 0) + c.get("skipped", 0),
                                                   "total": len(stages)}
    cost = defaultdict(list)
    for j in current_jobs:
        if j.get("node_hours_used") is not None:
            cost[j["stage"]].append(j)
    stage_cost = {}
    for sid, rows in sorted(cost.items()):
        used = [r["node_hours_used"] for r in rows]
        declared = next((r["node_hours_declared"] for r in rows if r.get("node_hours_declared")), None)
        stage_cost[sid] = {"jobs": len(rows), "used_median": _q(used, 0.5), "used_p90": _q(used, 0.9),
                           "declared": declared, "queue_wait_h_median": _q([r["queue_wait_h"] for r in rows], 0.5),
                           "failed": sum(1 for r in rows if r.get("end_state") != "completed")}
    sigs = defaultdict(lambda: {"count": 0, "stages": set(), "branches": set(), "example": None})
    for e in recent:
        if e.get("signature"):
            s = sigs[e["signature"]]
            s["count"] += 1
            s["stages"].add(e.get("stage"))
            s["branches"].add(e.get("branch"))
            s["example"] = s["example"] or e.get("log")
    errors = sorted(({"signature": k, "count": v["count"], "stages": sorted(x for x in v["stages"] if x),
                      "branches": sorted(x for x in v["branches"] if x), "example_log": v["example"]}
                     for k, v in sigs.items()), key=lambda x: -x["count"])[:15]
    for tsv in root.glob("hypotheses/cycle-*/H*/run/active-learning-fanout/shard-failures.tsv"):
        branch = tsv.parts[-4]
        for line in tsv.read_text(errors="replace").splitlines():
            at, log, msg = (line.split("\t") + ["", "", ""])[:3]
            if at < cutoff:
                continue
            s = sigs[signature(msg) or msg[:120] or "shard failed (no message)"]
            s["count"] += 1
            s["stages"].add("active_learning:shard")
            s["branches"].add(branch)
            s["example"] = s["example"] or log
    decisions = [e for e in events if e.get("kind") in ("decision", "llm_call", "env_check", "driver")][-20:]
    llm = [e for e in recent if e.get("kind") == "llm_call"]
    try:
        from .approvals import Authority
        budget = Authority(root).status()
    except Exception as exc:  # noqa: BLE001
        budget = {"error": str(exc)}
    digest = {
        "built_at": now.isoformat(timespec="seconds"), "window_hours": since_hours,
        "inputs_sha256": {"events": _sha(ev_path), "job_records": _sha(jr_path), "ledger": _sha(root / "agents" / "ledger.jsonl")},
        "sources": {"events": str(ev_path), "job_records": str(jr_path), "status": str(root / "campaign-status.json")},
        "budget": budget, "branches": branches, "stage_cost": stage_cost,
        "slurm": {"jobs_recorded": len(current_jobs),
              "failed": sum(1 for j in current_jobs if j.get("end_state") != "completed"),
              "resubmits": sum(int(j.get("resubmits", 0)) for j in current_jobs),
              "lifetime_jobs_recorded": len(jobs),
              "lifetime_failed": sum(1 for j in jobs if j.get("end_state") != "completed"),
              "failure_window_start": cutoff},
        "errors": errors,
        "llm": {"calls": len(llm), "failures": sum(1 for e in llm if not e.get("ok")),
                "fallbacks": sum(1 for e in llm if e.get("fallback")),
                "seconds_median": _q([e.get("seconds", 0) for e in llm], 0.5)},
        "recent_decisions": decisions,
        "event_counts": dict(Counter(e.get("kind") for e in recent)),
    }
    text = json.dumps(digest, sort_keys=True, default=str)
    while len(text.encode()) > DIGEST_MAX_BYTES and (digest["recent_decisions"] or digest["errors"]):
        if digest["recent_decisions"]:
            digest["recent_decisions"] = digest["recent_decisions"][len(digest["recent_decisions"]) // 2 + 1:]
        else:
            digest["errors"] = digest["errors"][:-1]
        digest["truncated"] = True
        text = json.dumps(digest, sort_keys=True, default=str)
    return digest


def write_digest(root: Path, *, min_interval_s: float = 3600.0) -> Path | None:
    """Rewrite ops-digest.json at most once per interval (DIGEST_INTERVAL_S); returns the path when written."""
    path = Path(root) / "ops-digest.json"
    interval = float(os.environ.get("DIGEST_INTERVAL_S", min_interval_s))
    if path.is_file() and (dt.datetime.now().timestamp() - path.stat().st_mtime) < interval:
        return None
    digest = build_digest(root)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(digest, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)
    return path
