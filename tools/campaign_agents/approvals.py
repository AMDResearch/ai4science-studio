"""Signed approval files: the only way an agent may spend compute.

OUTPUT_DIR/agents/approvals/<scope>.yaml, written by a person, never by an agent:

    scope: finetune_hpo          # a stage id, or an agent scope (finetune_hpo, scf_tuning, ...)
    approved_by: <name>
    approved_on: 2026-12-08
    expires: 2026-12-15
    account: lrn130
    max_node_hours: 20
    note: first HPO pass

The coordinator passes max_node_hours to the engine as MATSIM_MAX_NODE_HOURS and stops when the ledger reaches it.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

REQUIRED = ("scope", "approved_by", "approved_on", "expires", "account", "max_node_hours")


@dataclass
class Approval:
    scope: str
    approved_by: str
    approved_on: dt.date
    expires: dt.date
    account: str
    max_node_hours: float
    path: Path


class ApprovalError(Exception):
    pass


def load(output_dir: Path, scope: str, *, today: dt.date | None = None) -> Approval:
    path = Path(output_dir) / "agents" / "approvals" / f"{scope}.yaml"
    if not path.is_file():
        raise ApprovalError(f"no approval for {scope}: {path} (a person writes it; agents never do)")
    data = yaml.safe_load(path.read_text()) or {}
    missing = [k for k in REQUIRED if k not in data]
    if missing:
        raise ApprovalError(f"{path}: missing {', '.join(missing)}")
    if data["scope"] != scope:
        raise ApprovalError(f"{path}: scope {data['scope']!r} does not match {scope!r}")
    approval = Approval(
        scope=scope,
        approved_by=str(data["approved_by"]),
        approved_on=_date(data["approved_on"]),
        expires=_date(data["expires"]),
        account=str(data["account"]),
        max_node_hours=float(data["max_node_hours"]),
        path=path,
    )
    if approval.max_node_hours <= 0:
        raise ApprovalError(f"{path}: max_node_hours must be positive")
    if (today or dt.date.today()) > approval.expires:
        raise ApprovalError(f"{path}: expired on {approval.expires}")
    return approval


def _date(value) -> dt.date:
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value))


class Ledger:
    """Node-hours reserved and consumed per approval scope (OUTPUT_DIR/agents/ledger.jsonl, append-only)."""

    def __init__(self, output_dir: Path):
        self.path = Path(output_dir) / "agents" / "ledger.jsonl"

    def entries(self, scope: str) -> list[dict]:
        if not self.path.is_file():
            return []
        rows = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        return [r for r in rows if r["scope"] == scope]

    def used(self, scope: str) -> float:
        """Reserved jobs count at their reservation until their consumption is recorded."""
        total = 0.0
        consumed = {r["job"]: r["node_hours"] for r in self.entries(scope) if r["kind"] == "consumed"}
        for r in self.entries(scope):
            if r["kind"] == "reserved":
                total += consumed.get(r["job"], r["node_hours"])
        return total

    def reserve(self, approval: Approval, job: str, node_hours: float) -> None:
        if self.used(approval.scope) + node_hours > approval.max_node_hours + 1e-9:
            raise ApprovalError(
                f"{approval.scope}: {node_hours} node-hours would exceed the approved {approval.max_node_hours} "
                f"({self.used(approval.scope):.2f} already used or reserved)"
            )
        self._append({"scope": approval.scope, "kind": "reserved", "job": job, "node_hours": node_hours})

    def consume(self, scope: str, job: str, node_hours: float) -> None:
        self._append({"scope": scope, "kind": "consumed", "job": job, "node_hours": node_hours})

    def _append(self, row: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row["at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        with self.path.open("a") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
