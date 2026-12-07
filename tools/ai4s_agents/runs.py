"""Read-only run-dir readers: agents.jsonl, telemetry/<jobid>/{events,heartbeat}.jsonl, outcome.json / workload.json.

The run dir lives on Lustre: only plain file reads here (no git, no writes). Bad lines are skipped and reported, never fatal.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

MAX_DEPTH = 4
MAX_FILES = 500
TAIL_BYTES = 65536


def read_jsonl(path: Path, tail: bool = False) -> tuple[list[dict], int]:
    """Parsed object lines and the count of skipped lines. `tail` reads only the last 64 KiB (heartbeat files grow for hours)."""
    try:
        with open(path, "rb") as fh:
            if tail:
                size = fh.seek(0, os.SEEK_END)
                fh.seek(max(0, size - TAIL_BYTES))
            raw = fh.read().decode("utf-8", "replace")
    except OSError:
        return [], 0
    lines = raw.splitlines()
    if tail and lines and len(raw) >= TAIL_BYTES:
        lines = lines[1:]  # first line may be cut
    out, bad = [], 0
    for ln in lines:
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except ValueError:
            bad += 1
            continue
        if isinstance(obj, dict):
            out.append(obj)
        else:
            bad += 1
    return out, bad


def latest_events(events: list[dict]) -> dict[str, dict]:
    """agents.jsonl: the latest line per agent_id wins (file order breaks ts ties)."""
    best: dict[str, dict] = {}
    for e in events:
        aid = e.get("agent_id")
        if not isinstance(aid, str):
            continue
        if aid not in best or str(e.get("ts", "")) >= str(best[aid].get("ts", "")):
            best[aid] = e
    return best


def telemetry_root(run_dir: Path) -> Path | None:
    for cand in (run_dir / "telemetry", run_dir):
        if cand.is_dir() and any(c.is_dir() and c.name.isdigit() for c in _listdir(cand)):
            return cand
    return None


def _listdir(p: Path) -> list[Path]:
    try:
        return sorted(p.iterdir())
    except OSError:
        return []


def read_telemetry(run_dir: Path) -> dict[str, dict[str, Any]]:
    """{slurm_jobid: {dir, source, reason, stage_id, hosts, start, end, last_heartbeat, gpu_util_mean, omnistat, bad_lines}}."""
    root = telemetry_root(run_dir)
    out: dict[str, dict[str, Any]] = {}
    if root is None:
        return out
    for d in _listdir(root):
        if not (d.is_dir() and d.name.isdigit()):
            continue
        ev, bad1 = read_jsonl(d / "events.jsonl")
        hb, bad2 = read_jsonl(d / "heartbeat.jsonl", tail=True)
        rec: dict[str, Any] = {"dir": str(d), "source": None, "reason": None, "stage_id": None, "hosts": [], "start": None, "end": None,
                               "last_heartbeat": None, "gpu_util_mean": None, "omnistat": None, "bad_lines": bad1 + bad2}
        for e in ev:
            kind = e.get("event")
            if kind == "start":
                rec.update(source=e.get("source"), reason=e.get("reason"), stage_id=e.get("stage_id"), hosts=list(e.get("hosts") or []), start=e.get("ts"))
            elif kind == "end":
                rec["end"] = e.get("ts")
            if rec["stage_id"] in (None, "unknown") and e.get("stage_id") not in (None, "unknown"):
                rec["stage_id"] = e.get("stage_id")
        if hb:
            last = hb[-1]
            rec.update(last_heartbeat=last.get("ts"), omnistat=last.get("omnistat"), gpu_util_mean=last.get("gpu_util_mean"))
        if ev or hb:
            out[d.name] = rec
    return out


def find_artifacts(run_dir: Path, stage_ids: list[str]) -> dict[str | None, dict[str, Any]]:
    """outcome.json / workload.json under the run dir. Keyed by stage id when the file sits under a dir named like the stage, else None
    (run-level). {key: {artifacts: [relpath], n_outcomes, n_converged, converged, energy}}. Bounded walk (depth 4, 500 files)."""
    out: dict[str | None, dict[str, Any]] = {}
    seen = 0
    base_depth = len(run_dir.parts)
    for dirpath, dirnames, filenames in os.walk(run_dir):
        depth = len(Path(dirpath).parts) - base_depth
        if depth >= MAX_DEPTH:
            dirnames[:] = []
        dirnames[:] = [d for d in sorted(dirnames) if d not in (".git", "omnistat-db")]
        for fn in sorted(filenames):
            if fn not in ("outcome.json", "workload.json"):
                continue
            seen += 1
            if seen > MAX_FILES:
                return out
            path = Path(dirpath) / fn
            rel = path.relative_to(run_dir)
            key = next((s for s in stage_ids if s in rel.parts[:-1]), None)
            rec = out.setdefault(key, {"artifacts": [], "n_outcomes": 0, "n_converged": 0, "converged": None, "energy": None})
            rec["artifacts"].append(str(rel))
            if fn == "outcome.json":
                try:
                    obj = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue
                if not isinstance(obj, dict):
                    continue
                rec["n_outcomes"] += 1
                if obj.get("converged") is True:
                    rec["n_converged"] += 1
                rec["converged"] = (rec["n_converged"] == rec["n_outcomes"])
                e = obj.get("energy", obj.get("energy_ev"))
                if isinstance(e, (int, float)) and not isinstance(e, bool):
                    rec["energy"] = float(e)
    return out
