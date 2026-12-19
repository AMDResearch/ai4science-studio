"""Bounded operations advice over the campaign evidence digest."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path

from . import events

PAUSE_SECONDS = 3600


def decision_path(root: Path) -> Path:
    return Path(root) / "agents" / "operations" / "decision.json"


def current_decision(root: Path, *, queue_headroom: bool = False) -> dict:
    """The active pause, if any. A pause ends early when the caller reports submit headroom again."""
    path = decision_path(root)
    if not path.is_file():
        return {"action": "continue"}
    try:
        row = json.loads(path.read_text())
        expiry = dt.datetime.fromisoformat(row["expires_at"])
        if row.get("action") == "pause_submissions" and expiry > dt.datetime.now(dt.timezone.utc):
            if queue_headroom and row.get("cause") == "submit_limit":
                _lift(path, row, "user queue has submit headroom again")
                return {"action": "continue"}
            return row
    except (KeyError, ValueError, OSError):
        pass
    return {"action": "continue"}


def _lift(path: Path, row: dict, why: str) -> None:
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    row.update(expires_at=now, lifted={"at": now, "why": why})
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    events.emit(path.parents[2], "operations_decision", action="continue", reason=why)


def _submit_limit_cause(digest: dict) -> bool:
    text = json.dumps(digest, default=str)
    return "AssocMaxSubmitJobLimit" in text or "job submit limit" in text


def review(campaign_data: dict, root: Path, campaign_dir: Path) -> dict | None:
    """Review a new digest. The only enforceable LLM action is a one-hour pause on new compute submissions."""
    root = Path(root)
    digest_path = root / "ops-digest.json"
    if not digest_path.is_file():
        return None
    digest = json.loads(digest_path.read_text())
    digest_sha = hashlib.sha256(json.dumps(digest, sort_keys=True, default=str).encode()).hexdigest()
    path = decision_path(root)
    if path.is_file():
        try:
            if json.loads(path.read_text()).get("input_sha256") == digest_sha:
                return None
        except (ValueError, OSError):
            pass
    from . import llm

    try:
        reply = llm.propose_json(
            campaign_data,
            "operations",
            "Manage operational risk using the evidence only. Choose continue or pause_submissions. "
            "A pause applies only to new compute submissions and lasts at most one hour. "
            "Never request more budget, approvals, changed caps, or cancellation of running jobs. "
            'Return JSON {"action":"continue|pause_submissions","reason":"...","pillars":[ids]}.',
            json.dumps(digest, sort_keys=True, default=str),
            campaign_dir=campaign_dir,
        )
        action = reply.get("action")
        if action not in {"continue", "pause_submissions"}:
            raise ValueError(f"invalid operations action {action!r}")
        row = {"action": action, "reason": str(reply.get("reason", ""))[:500], "input_sha256": digest_sha,
               "pillars": reply.get("pillars"), "pillars_sha256": reply.get("_pillars_sha256"),
               "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
               "expires_at": (dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=PAUSE_SECONDS)).isoformat()}
        if action == "continue":
            row["expires_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        elif _submit_limit_cause(digest):
            row["cause"] = "submit_limit"
    except Exception as exc:  # noqa: BLE001
        row = {"action": "continue", "reason": f"operations LLM unavailable: {type(exc).__name__}",
               "input_sha256": digest_sha, "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
               "expires_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    events.emit(root, "operations_decision", action=row["action"], reason=row["reason"],
                input_sha256=digest_sha, pillars_sha256=row.get("pillars_sha256"))
    return row

def decide_optional(campaign_data: dict, output_dir: Path, st, campaign_dir: Path, *, use_llm: bool = True) -> dict:
    """Run or skip an optional approval stage, decided once by the operations supervisor; "wait" retries next tick."""
    output_dir = Path(output_dir)
    path = output_dir / "agents" / "operations" / f"optional-{st.id}.json"
    if path.is_file():
        return json.loads(path.read_text())
    from . import approvals
    budget = approvals.Authority(output_dir).status() or {}
    need = float(st.node_hours or 0)
    digest_path = events.campaign_root(output_dir) / "ops-digest.json"
    evidence = {"stage": st.id, "description": st.raw.get("description", ""), "node_hours_per_job": need,
                "walltime_per_job": "03:00:00", "budget": budget,
                "digest": json.loads(digest_path.read_text()) if digest_path.is_file() else None}
    if not use_llm:
        return {"action": "wait", "reason": "operations LLM disabled"}
    from . import llm
    try:
        reply = llm.propose_json(
            campaign_data, "operations",
            "You supervise the campaign's compute. Decide whether to run ONE optional stage, from the evidence only: "
            "its measured run time, node-hours per job, the remaining envelope budget, the queue and campaign progress. "
            "Run it only if its expected total cost fits the budget without starving the active-learning pyramid. "
            'Return JSON {"action":"run|skip","reason":"...","pillars":[ids]}.',
            json.dumps(evidence, sort_keys=True, default=str), campaign_dir=campaign_dir)
        if reply.get("action") not in {"run", "skip"}:
            raise ValueError(f"invalid action {reply.get('action')!r}")
    except Exception as exc:  # noqa: BLE001
        return {"action": "wait", "reason": f"operations LLM unavailable: {type(exc).__name__}"}
    row = {"action": reply["action"], "reason": str(reply.get("reason", ""))[:500], "pillars": reply.get("pillars"),
           "pillars_sha256": reply.get("_pillars_sha256")}
    remaining = float(budget.get("remaining") or 0)
    if row["action"] == "run" and remaining < need:
        row.update(action="skip", reason=f"bound: {remaining:g} node-hours left < {need:g}; {row['reason']}")
    row.update(stage=st.id, budget=budget, created_at=dt.datetime.now(dt.timezone.utc).isoformat())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    events.emit(output_dir, "optional_stage_decision", stage=st.id, action=row["action"], reason=row["reason"])
    return row
