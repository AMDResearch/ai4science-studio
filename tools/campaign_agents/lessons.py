"""What each LLM role learnt in earlier cycles (all branches) and in its own branch this cycle, given to it with every request.

agents/lessons/<role>.jsonl at the campaign root holds compact numeric outcomes, written by plain code when a
decision's result is known (never the model's own reasoning: P1, P3). context(role) returns a bounded block for the
prompt: the role's lessons across cycles and branches, aggregates of the same, and the campaign evidence digest.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .events import _where, campaign_root
from .jsonl import append_jsonl, read_jsonl

MAX_ROWS = 40
MAX_BYTES = 12_000
DIGEST_KEYS = ("budget", "stage_cost", "slurm", "errors", "llm")


def path(output_dir: Path, role: str) -> Path:
    return campaign_root(output_dir) / "agents" / "lessons" / f"{role}.jsonl"


def record(output_dir: Path, role: str, kind: str, **fields) -> None:
    """One lesson: numbers and categories only. Never raises."""
    try:
        where = _where(output_dir)
        row = {"kind": kind, **where, **{k: v for k, v in fields.items() if v is not None}}
        append_jsonl(path(output_dir, role), row)
    except Exception:  # noqa: BLE001
        pass


def _aggregate(rows: list[dict]) -> dict:
    """Counts per kind and per (kind, outcome) over every cycle, so old cycles still weigh in once trimmed."""
    out = {"per_cycle": dict(Counter(r.get("cycle") for r in rows)),
           "per_kind": dict(Counter(r.get("kind") for r in rows))}
    outcome = defaultdict(Counter)
    for r in rows:
        if "outcome" in r:
            outcome[r.get("kind")][str(r["outcome"])] += 1
    if outcome:
        out["outcomes"] = {k: dict(v) for k, v in outcome.items()}
    return out


def context(output_dir: Path, role: str) -> dict:
    """The history block for one role's prompt (bounded); its sha256 is recorded with the decision."""
    root = campaign_root(output_dir)
    here = _where(output_dir)
    # Equal footing: every branch's earlier cycles, but within the current cycle only this branch's own rows.
    rows = [r for r in read_jsonl(path(output_dir, role))
            if r.get("cycle", 0) < here.get("cycle", 0) or r.get("branch") == here.get("branch")]
    block = {"role": role, "current": here, "lessons_total": len(rows), "aggregate": _aggregate(rows),
             "lessons": rows[-MAX_ROWS:],
             "note": "Rows of earlier cycles come from every branch (other compositions); this cycle's rows are this branch's only."}
    digest = root / "ops-digest.json"
    if digest.is_file():
        try:
            d = json.loads(digest.read_text())
            block["campaign_evidence"] = {k: d[k] for k in DIGEST_KEYS if k in d}
        except ValueError:
            pass
    text = json.dumps(block, sort_keys=True, default=str)
    while len(text.encode()) > MAX_BYTES and block["lessons"]:
        block["lessons"] = block["lessons"][len(block["lessons"]) // 4 + 1:]
        block["trimmed"] = True
        text = json.dumps(block, sort_keys=True, default=str)
    if len(text.encode()) > MAX_BYTES:
        block.pop("campaign_evidence", None)
        text = json.dumps(block, sort_keys=True, default=str)
    block["sha256"] = hashlib.sha256(text.encode()).hexdigest()[:16]
    return block


def earlier_trials(output_dir: Path, rel: str, limit: int = 60) -> list[dict]:
    """Settled trials of the same agent in earlier cycles (any branch), marked with their cycle and branch."""
    root, here = campaign_root(output_dir), _where(output_dir)
    out = []
    for p in sorted(root.glob(f"hypotheses/cycle-*/H*/run/{rel}")):
        where = _where(p.parent)
        if where.get("cycle", 0) >= here.get("cycle", 0):
            continue
        for r in read_jsonl(p):
            if r.get("status") in ("done", "diverged", "unstable", "failed"):
                out.append({"cycle": where.get("cycle"), "branch": where.get("branch"), "config": r.get("config"),
                            "status": r.get("status"),
                            "metrics": {k: v for k, v in (r.get("metrics") or {}).items()
                                        if isinstance(v, (int, float, bool))}})
    return out[-limit:]
