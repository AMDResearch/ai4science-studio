"""Signed compute authority: a per-scope approval, or the campaign budget envelope.

Per-scope approval, OUTPUT_DIR/agents/approvals/<scope>.yaml, written by a person, never by an agent:

    scope: finetune_hpo          # a stage id, or an agent scope (finetune_hpo, scf_tuning, ...)
    approved_by: <name>
    approved_on: 2026-12-08
    expires: 2026-12-15
    account: lrn130
    max_node_hours: 20

Budget envelope, OUTPUT_DIR/agents/approvals/envelope.yaml, signed once for a whole multi-cycle campaign:

    scope: envelope
    approved_by: <name>
    approved_on: 2026-12-08
    expires: 2027-01-31
    account: lrn130
    reservation: null            # optional
    max_node_hours: 5000         # total over the envelope
    caps:
      per_day: 400               # node-hours reserved per UTC day
      per_job: 200               # largest single job
      per_scope: {finetune_hpo: 200, scf_tuning: 100, active_learning: 3000}   # optional, any scope
    max_failed_fraction: 0.2     # stop when more than this fraction of the last 20 recorded jobs failed

Inside the envelope agents submit without asking. A job that would break any cap is refused, never trimmed. Stages
marked outside_envelope in campaign.yaml (single runs of hundreds of node-hours) still need their own approval, but
while an envelope is signed every own-approved reservation also counts against its total (owner, 2026-12-08).
The coordinator passes the job's node-hours to the engine as MATSIM_MAX_NODE_HOURS. Studio's optional node_hour_cap (AI4S_NODE_HOUR_CAP) is a second,
independent hard stop on every reservation: the stricter of the cap and the approvals applies.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import os
import time
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .jsonl import append_jsonl, read_jsonl

REQUIRED = ("scope", "approved_by", "approved_on", "expires", "account", "max_node_hours")
ENVELOPE = "envelope"
MAX_CAMPAIGN_NODE_HOURS = 60000.0


@dataclass
class Approval:
    scope: str
    approved_by: str
    approved_on: dt.date
    expires: dt.date
    account: str
    max_node_hours: float
    path: Path
    caps: dict = field(default_factory=dict)
    reservation: str | None = None  # Slurm reservation name from the approval file
    resources: dict = field(default_factory=dict)  # signed job shape, exported to the stage as NAME=value
    max_failed_fraction: float | None = None
    ledger_job: str | None = None  # ledger key of the reservation just made (BUDGET_RESERVATION_ID)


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
        caps=dict(data.get("caps") or {}),
        reservation=data.get("reservation"),
        max_failed_fraction=data.get("max_failed_fraction"),
        resources={str(k).upper(): str(v) for k, v in (data.get("resources") or {}).items()},
    )
    if approval.max_node_hours <= 0:
        raise ApprovalError(f"{path}: max_node_hours must be positive")
    if scope == ENVELOPE and approval.max_node_hours > MAX_CAMPAIGN_NODE_HOURS:
        raise ApprovalError(f"{path}: max_node_hours exceeds the campaign ceiling {MAX_CAMPAIGN_NODE_HOURS:g}")
    if (today or dt.datetime.now(dt.timezone.utc).date()) > approval.expires:
        raise ApprovalError(f"{path}: expired on {approval.expires}")
    return approval


def _date(value) -> dt.date:
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value))


class Ledger:
    """Node-hours reserved and consumed per approval scope (OUTPUT_DIR/agents/ledger.jsonl, append-only)."""

    def __init__(self, output_dir: Path):
        self.path = Path(output_dir) / "agents" / "ledger.jsonl"

    def entries(self, scope: str) -> list[dict]:
        return [r for r in read_jsonl(self.path) if r["scope"] == scope]

    def used(self, scope: str) -> float:
        """Reserved jobs count at their reservation until their consumption is recorded."""
        total = 0.0
        rows = self.entries(scope)
        consumed = {r["job"]: r["node_hours"] for r in rows if r["kind"] == "consumed"}
        released = {r["job"] for r in rows if r["kind"] == "released"}
        for r in rows:
            if r["kind"] == "reserved" and r["job"] not in released:
                total += consumed.get(r["job"], r["node_hours"])
        return total

    @contextlib.contextmanager
    def locked(self):
        """Serialise check-then-append across concurrent agent processes (flock on a sibling lock file)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_name(self.path.name + ".lock"), "a") as fh:
            deadline = time.monotonic() + float(os.environ.get("LEDGER_LOCK_TIMEOUT_S", "300"))
            while True:
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() > deadline:
                        raise ApprovalError(f"ledger lock {fh.name} held for more than the timeout") from None
                    time.sleep(0.2)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def reserve(self, approval: Approval, job: str, node_hours: float) -> None:
        if self.used(approval.scope) + node_hours > approval.max_node_hours + 1e-9:
            raise ApprovalError(
                f"{approval.scope}: {node_hours} node-hours would exceed the approved {approval.max_node_hours} "
                f"({self.used(approval.scope):.2f} already used or reserved)"
            )
        self._append({"scope": approval.scope, "kind": "reserved", "job": job, "node_hours": node_hours})

    def used_total(self) -> float:
        """Node-hours reserved or consumed across every scope, each job once (a stage reservation is mirrored under the envelope scope with the same job id)."""
        jobs: dict[str, float] = {}
        rows = self._rows()
        released = {r["job"] for r in rows if r["kind"] == "released"}
        consumed = {r["job"]: r["node_hours"] for r in rows if r["kind"] == "consumed"}
        for r in rows:
            if r["kind"] == "reserved" and r["job"] not in released:
                jobs.setdefault(r["job"], consumed.get(r["job"], r["node_hours"]))
        return sum(jobs.values())

    def release(self, job: str, reason: str) -> None:
        """A reservation whose job never reached Slurm (submission refused) frees its node-hours in every scope."""
        with self.locked():
            for scope in sorted({r["scope"] for r in self._rows() if r.get("job") == job and r["kind"] == "reserved"}):
                self._append({"scope": scope, "kind": "released", "job": job, "node_hours": 0.0, "reason": reason})

    def reset_failure_window(self, reason: str) -> None:
        self._append({"scope": ENVELOPE, "kind": "failure_window_reset", "job": "", "node_hours": 0.0, "reason": reason})

    def consume(self, scope: str, job: str, node_hours: float) -> None:
        self._append({"scope": scope, "kind": "consumed", "job": job, "node_hours": node_hours})

    def outcome(self, scope: str, job: str, ok: bool) -> None:
        """Record a finished job's result; the envelope stops when too many recent jobs failed."""
        self._append({"scope": scope, "kind": "outcome", "job": job, "ok": bool(ok), "node_hours": 0.0})

    def reconcile_sacct(self, scope: str, job: str, *, sacct_job: str | list[str] | None = None) -> float:
        """Replace a reservation with Slurm's elapsed node-hours and record overruns."""
        if any(r.get("kind") == "consumed" and r.get("job") == job for r in self.entries(scope)):
            return next(r["node_hours"] for r in reversed(self.entries(scope))
                        if r.get("kind") == "consumed" and r.get("job") == job)
        scheduler_ids = [sacct_job] if isinstance(sacct_job, str) else (sacct_job or [job])
        actual = 0.0
        for scheduler_id in scheduler_ids:
            result = subprocess.run(
                ["sacct", "-X", "-n", "-P", "-j", str(scheduler_id),
                 "--format=ElapsedRaw,AllocNodes"], check=True, capture_output=True, text=True)
            # One line per allocation: an array job has one per task, and every task's usage counts.
            lines = [value for value in result.stdout.splitlines() if value.strip()]
            if not lines:
                raise ApprovalError(f"sacct returned no usage for {scope}/{job} (Slurm job {scheduler_id})")
            for line in lines:
                fields = line.split("|", 1)
                if len(fields) != 2 or not fields[0].strip() or not fields[1].strip():
                    raise ApprovalError(f"sacct returned no usage for {scope}/{job} (Slurm job {scheduler_id})")
                actual += float(fields[0]) * float(fields[1]) / 3600.0
        reserved = next((r["node_hours"] for r in self.entries(scope)
                         if r["kind"] == "reserved" and r["job"] == job), None)
        if reserved is None:
            raise ApprovalError(f"no reservation for {scope}/{job}")
        self.consume(scope, job, actual)
        if actual > reserved + 1e-9:
            self._append({"scope": scope, "kind": "overrun", "job": job,
                          "reserved": reserved, "actual": actual})
            raise ApprovalError(f"{scope}/{job}: Slurm usage {actual:.2f} exceeds reservation {reserved:.2f}")
        return actual

    def _rows(self) -> list[dict]:
        return read_jsonl(self.path)

    def _append(self, row: dict) -> None:
        row["at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        append_jsonl(self.path, row)
        from .events import emit
        emit(self.path.parent.parent, "ledger", ledger_kind=row.get("kind"), scope=row.get("scope"),
             stage=row.get("for"), job=row.get("job"), node_hours=row.get("node_hours"), reason=row.get("reason"))


def studio_node_hour_cap() -> float | None:
    """Studio's campaign `node_hour_cap` (AI4S_NODE_HOUR_CAP: exported by tools/hpc/campaign_launch.sh, and set by `python -m campaign_agents` from the campaign
    file). A hard stop next to the signed approvals: the stricter of the two applies. Unset, empty or not a positive number: no Studio cap."""
    raw = os.environ.get("AI4S_NODE_HOUR_CAP", "").strip()
    try:
        cap = float(raw) if raw else None
    except ValueError:
        return None
    return cap if cap is not None and cap > 0 else None


class Authority:
    """Who may spend for a scope: its own signed approval, else the envelope (unless outside_envelope)."""

    def __init__(self, output_dir: Path, *, today: dt.date | None = None):
        self.output_dir = Path(output_dir)
        self.ledger = Ledger(output_dir)
        self.today = today

    def resolve(self, scope: str, *, outside_envelope: bool = False) -> Approval:
        try:
            return load(self.output_dir, scope, today=self.today)
        except ApprovalError as own:
            if outside_envelope:
                raise ApprovalError(f"{scope} is outside the envelope and needs its own approval: {own}") from None
            try:
                return load(self.output_dir, ENVELOPE, today=self.today)
            except ApprovalError as env:
                raise ApprovalError(f"no approval for {scope} and no usable envelope ({env})") from None

    def reserve(self, scope: str, job: str, node_hours: float, *, outside_envelope: bool = False,
                jobs: int = 1) -> Approval:
        """Check every cap, then reserve under the authority's scope. Refuses; never trims a job to fit.
        ``jobs``: Slurm jobs the reservation covers (per_job applies to each)."""
        with self.ledger.locked():
            cap = studio_node_hour_cap()
            if cap is not None:
                used = self.ledger.used_total()
                if used + node_hours > cap + 1e-9:
                    raise ApprovalError(
                        f"{scope}: {node_hours} node-hours would exceed the Studio node-hour cap {cap:g} (campaign node_hour_cap / AI4S_NODE_HOUR_CAP; "
                        f"{used:.1f} used or reserved over all scopes); the stricter of the cap and the signed approval applies")
            return self._reserve(scope, job, node_hours, outside_envelope=outside_envelope, jobs=jobs)

    def _reserve(self, scope: str, job: str, node_hours: float, *, outside_envelope: bool, jobs: int = 1) -> Approval:
        appr = self.resolve(scope, outside_envelope=outside_envelope)
        if appr.scope != ENVELOPE:
            try:
                env = load(self.output_dir, ENVELOPE, today=self.today)
            except ApprovalError:
                env = None
            if env is not None and self.ledger.used(ENVELOPE) + node_hours > env.max_node_hours + 1e-9:
                raise ApprovalError(f"{scope}: {node_hours} node-hours would exceed the envelope total "
                                    f"{env.max_node_hours} ({self.ledger.used(ENVELOPE):.1f} used or reserved)")
            self.ledger.reserve(appr, job, node_hours)
            if env is not None:
                self.ledger._append({"scope": ENVELOPE, "authority": scope, "for": scope, "kind": "reserved",
                                     "job": job, "node_hours": node_hours})
            appr.ledger_job = job
            return appr
        caps, rows = appr.caps, self.ledger._rows()
        env_rows = [r for r in rows if r.get("authority") == ENVELOPE]
        problems = []
        if self.ledger.used(ENVELOPE) + node_hours > appr.max_node_hours + 1e-9:
            problems.append(f"envelope total {appr.max_node_hours} (used or reserved {self.ledger.used(ENVELOPE):.1f})")
        if caps.get("per_job") is not None and node_hours > float(caps["per_job"]) * max(1, jobs) + 1e-9:
            problems.append(f"per_job cap {caps['per_job']}")
        day = dt.datetime.now(dt.timezone.utc).date().isoformat()
        released = {r["job"] for r in rows if r["kind"] == "released"}
        env_rows = [r for r in env_rows if r.get("job") not in released]
        consumed = {r["job"]: r["node_hours"] for r in rows
                if r["kind"] == "consumed" and r["scope"] == ENVELOPE}
        today_used = sum(consumed.get(r["job"], r["node_hours"]) for r in env_rows
                 if r["kind"] == "reserved" and r["at"].startswith(day))
        if caps.get("per_day") is not None and today_used + node_hours > float(caps["per_day"]) + 1e-9:
            problems.append(f"per_day cap {caps['per_day']} (today {today_used:.1f})")
        per_scope = caps.get("per_scope") or {}
        if scope in per_scope:
            used = sum(consumed.get(r["job"], r["node_hours"]) for r in env_rows
                       if r["kind"] == "reserved" and r.get("for") == scope)
            if used + node_hours > float(per_scope[scope]) + 1e-9:
                problems.append(f"per_scope cap {scope}={per_scope[scope]} (used {used:.1f})")
        # Outcomes before a failure-window reset were caused by fixed defects; they say nothing about current jobs.
        window = max([r["at"] for r in rows if r["kind"] == "failure_window_reset"] or [""])
        recent = [r for r in rows if r["kind"] == "outcome" and r.get("at", "") >= window][-20:]
        if appr.max_failed_fraction is not None and len(recent) >= 5:
            failed = sum(not r["ok"] for r in recent) / len(recent)
            if failed > float(appr.max_failed_fraction):
                problems.append(f"{failed:.0%} of the last {len(recent)} jobs failed "
                                f"(limit {float(appr.max_failed_fraction):.0%}): stopped until a person looks")
        if problems:
            raise ApprovalError(f"{scope}: {node_hours} node-hours refused by the envelope: " + "; ".join(problems))
        self.ledger._append({"scope": ENVELOPE, "authority": ENVELOPE, "for": scope, "kind": "reserved",
                             "job": job, "node_hours": node_hours})
        appr.ledger_job = job
        return appr

    def reconcile_job(self, scope: str, job: str, *, sacct_job: str | list[str] | None = None) -> float:
        """Reconcile stage and envelope reservations for a scheduler job."""
        rows = self.ledger._rows()
        reservations = [r for r in rows if r.get("kind") == "reserved" and r.get("job") == job]
        reservation = next((r for r in reservations if r.get("scope") != ENVELOPE), None)
        if reservation is None and reservations:
            reservation = reservations[-1]
        if reservation is None:
            raise ApprovalError(f"no reservation record for {scope}/{job}")
        ledger_scope = reservation["scope"]
        actual = self.ledger.reconcile_sacct(ledger_scope, job, sacct_job=sacct_job)
        envelope_reservation = next((r for r in reversed(rows) if r.get("scope") == ENVELOPE
                                     and r.get("kind") == "reserved" and r.get("job") == job), None)
        if envelope_reservation and ledger_scope != ENVELOPE and not any(
            r.get("scope") == ENVELOPE and r.get("kind") == "consumed" and r.get("job") == job
            for r in rows
        ):
            self.ledger.consume(ENVELOPE, job, actual)
        return actual

    def status(self) -> dict | None:
        try:
            appr = load(self.output_dir, ENVELOPE, today=self.today)
        except ApprovalError:
            return None
        used = self.ledger.used(ENVELOPE)
        return {"approved_by": appr.approved_by, "expires": str(appr.expires), "total": appr.max_node_hours,
                "used_or_reserved": round(used, 2), "remaining": round(appr.max_node_hours - used, 2), "caps": appr.caps}
