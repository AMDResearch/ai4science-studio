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


def current_decision(root: Path) -> dict:
    path = decision_path(root)
    if not path.is_file():
        return {"action": "continue"}
    try:
        row = json.loads(path.read_text())
        expiry = dt.datetime.fromisoformat(row["expires_at"])
        if row.get("action") == "pause_submissions" and expiry > dt.datetime.now(dt.timezone.utc):
            return row
    except (KeyError, ValueError, OSError):
        pass
    return {"action": "continue"}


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