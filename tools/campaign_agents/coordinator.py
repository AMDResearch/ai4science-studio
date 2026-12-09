"""The coordinator: walks the campaign stage graph. Plain code; no LLM decides anything here.

tick: every stage whose prerequisites are done runs once in plan mode. A stage that needs approval runs in execute mode
only when OUTPUT_DIR/agents/approvals/<stage>.yaml exists, is unexpired and still has budget. Stages blocked on an
upstream output are retried on the next tick; stages that need a person stop and are reported.
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

from . import approvals, graph, launch, policy, stage_agents
from .agent_log import AgentLog
from .state import Lock, State

MONITORS = ["stage states (agents/state.json)", "stage prerequisites (campaign.yaml)", "stage script exit codes",
            "signed approvals and the node-hour ledger (agents/approvals, ledger.jsonl)"]


def ready(campaign: graph.Campaign, state: State, sid: str) -> tuple[bool, str]:
    st = campaign.stages[sid]
    if st.blocked:
        return False, f"declared blocked: {st.blocked}"
    if st.script is None:
        return False, "no script (TODO in campaign.yaml)"
    if st.requires_flag and not campaign.flag(st.requires_flag):
        return False, f"{st.requires_flag} is false"
    allow_unqualified = campaign.data.get("execution_policy", {}).get("allow_unqualified_mlip", False)
    exploratory_qualification = allow_unqualified and "mlip" in st.uses and "mlip_qualification" in st.prereqs
    waiting = [p for p in sorted(st.prereqs)
               if state.stage(p)["state"] not in ("done", "skipped")
               and not (exploratory_qualification and p == "mlip_qualification"
                        and state.stage(p)["state"] in policy.HALT_STATES)]
    if waiting:
        return False, "waits for " + ", ".join(waiting)
    held = [p for p in sorted(st.prereqs)
            if (stage_agents.Reviews(state.root.parent).get(p) or {}).get("verdict") == "failed"
            and not (exploratory_qualification and p == "mlip_qualification")]
    if held:
        return False, "held by the reviewer: " + ", ".join(held) + " failed review"
    return True, ""


def tick(campaign_yaml: Path, output_dir: Path, *, plan_only: bool = False, use_llm: bool = True,
         env_extra: dict | None = None) -> list[tuple[str, str, str]]:
    """One pass over the stages. Safe to re-run after a crash: state is saved after every stage."""
    with Lock(output_dir):
        return _tick(campaign_yaml, output_dir, plan_only=plan_only, use_llm=use_llm, branch_env=env_extra or {})


def _tick(campaign_yaml: Path, output_dir: Path, *, plan_only: bool, use_llm: bool,
          branch_env: dict | None = None) -> list[tuple[str, str, str]]:
    campaign = graph.load(campaign_yaml)
    state = State(output_dir)
    alog = AgentLog(output_dir, "coordinator", MONITORS, campaign_dir=campaign_yaml.parent)
    cycle = alog.next_cycle()
    report = []
    for sid in _topological_order(campaign):
        st = campaign.stages[sid]
        current = state.stage(sid)["state"]
        if sid == "active_learning" and current == "done":
            next_cycle = output_dir / "agents" / "al-agent" / "next-cycle.env"
            if next_cycle.is_file() and "export AL_DECISION=stop" not in next_cycle.read_text():
                current = "planned"
                state.record(sid, state="planned", note="AL agent requested another cycle")
        if current in ("done", "skipped") or current in policy.HALT_STATES:
            report.append((sid, current, state.stage(sid).get("note", "")))
            continue
        if current in ("submitted", "running"):
            status, why = _poll_jobs(output_dir, sid)
            if status in ("submitted", "running"):
                state.record(sid, state=status, note=why)
                report.append((sid, status, why))
                continue
            jobs_path = output_dir / "agents" / "jobs.json"
            job_row = json.loads(jobs_path.read_text()).get(sid, {}) if jobs_path.is_file() else {}
            reservations = job_row.get("reservation_keys", [])
            if status == "failed":
                # Charge what Slurm used and count the failure toward the envelope's max_failed_fraction.
                if reservations:
                    auth = approvals.Authority(output_dir)
                    try:
                        auth.reconcile_job(sid, reservations[0], sacct_job=job_row.get("job_ids", []))
                    except (approvals.ApprovalError, OSError, ValueError) as exc:
                        why = f"{why}; accounting: {exc}"
                    auth.ledger.outcome(sid, reservations[0], ok=False)
                state.record(sid, state="failed", note=why)
                report.append((sid, "failed", why))
                continue
            try:
                auth = approvals.Authority(output_dir)
                if reservations:
                    auth.reconcile_job(sid, reservations[0], sacct_job=job_row.get("job_ids", []))
                    auth.ledger.outcome(sid, reservations[0], ok=True)
            except (approvals.ApprovalError, OSError, ValueError) as exc:
                state.record(sid, state="failed", note=f"Slurm accounting reconciliation failed: {exc}")
                report.append((sid, "failed", f"Slurm accounting reconciliation failed: {exc}"))
                continue
            if sid == "active_learning" and not (Path(output_dir) / "al-labels" / "labelled.extxyz").is_file():
                rc_c, log_c = launch.run_stage(campaign_yaml, sid, output_dir=output_dir, execute=False,
                                               env_extra={**(branch_env or {}), "AL_FANOUT_MODE": "collect"},
                                               log_dir=output_dir / "agents" / "stage-logs")
                if rc_c != 0:
                    why = f"{why}; label collection exited {rc_c} (see {log_c})"
            spec = stage_agents.load_groups(campaign_yaml.parent)[1]["specs"].get(sid, {})
            missing = [item for item in spec.get("outputs", []) if not (Path(output_dir) / item).exists()]
            if missing:
                reason = f"Slurm jobs completed; waiting for stage artifacts: {missing}"
                state.record(sid, state="running", note=reason)
                report.append((sid, "running", reason))
                continue
            al_next = output_dir / "agents" / "al-agent" / "next-cycle.env"
            al_continue = (sid == "active_learning" and al_next.is_file()
                           and "export AL_DECISION=stop" not in al_next.read_text())
            state_name = "planned" if al_continue else "done"
            state.record(sid, state=state_name, note=why)
            log = Path(state.stage(sid).get("log", ""))
            review = stage_agents.run_group_and_review(
                output_dir, campaign_yaml.parent, cycle, sid, exit_code=0, mode="execute",
                log=log if log.is_file() else None, campaign_data=campaign.data, use_llm=use_llm)
            if review["verdict"] == "failed":
                state.record(sid, state="failed", note="; ".join(review["problems"]))
                report.append((sid, "failed", "; ".join(review["problems"])))
            elif state_name == "planned":
                report.append((sid, "planned", f"{why}; cycle complete; next tick evaluates the AL decision"))
            else:
                report.append((sid, "done", f"{why}; review {review['verdict']}"))
            continue
        ok, why = ready(campaign, state, sid)
        if not ok:
            report.append((sid, "waiting", why))
            continue
        execute, env_extra, note = _execute_decision(st, output_dir, plan_only, current)
        if note.startswith(BUDGET_WAIT):
            # Out of budget: pause this stage, keep everything else (and the queue) going; retried next tick.
            state.record(sid, state="waiting_budget", note=note)
            report.append((sid, "waiting_budget", note))
            continue
        if not plan_only and not (st.needs_approval or st.compute):
            execute = True
        env_extra = {**(branch_env or {}), **env_extra}
        if (campaign.data.get("execution_policy", {}).get("allow_unqualified_mlip", False)
                and "mlip" in st.uses and sid != "mlip_qualification"):
            env_extra["ALLOW_UNQUALIFIED_MLIP"] = "1"
        rc, log = launch.run_stage(campaign_yaml, sid, output_dir=output_dir, execute=execute,
                                   env_extra=env_extra, log_dir=output_dir / "agents" / "stage-logs")
        log_text = log.read_text(errors="replace") if log.is_file() else ""
        new = policy.state_for(rc, mode="execute" if execute else "plan", optional=st.optional)
        if execute and rc == 0:
            job_ids = _submitted_job_ids(log_text)
            if job_ids:
                new = "submitted"
                note = f"submitted Slurm jobs {job_ids}; downstream stages wait for collection"
                _record_job(output_dir, sid, job_ids, note,
                            env_extra.get("BUDGET_RESERVATION_ID", ""))
        if new == "planned" and st.needs_approval:
            new = "awaiting_approval"
        if sid == "active_learning" and not execute:
            next_cycle = output_dir / "agents" / "al-agent" / "next-cycle.env"
            if next_cycle.is_file() and "export AL_DECISION=stop" not in next_cycle.read_text():
                new = "planned"
        state.record(sid, state=new, exit_code=rc, mode="execute" if execute else "plan", log=str(log), note=note)
        review = stage_agents.run_group_and_review(
            output_dir, campaign_yaml.parent, cycle, sid, exit_code=rc, mode="execute" if execute else "plan",
            log=log, campaign_data=campaign.data, use_llm=use_llm)
        if new == "awaiting_approval" and not note.startswith("approved"):
            stage_agents.draft_approval(output_dir, st, cycle)
        report.append((sid, new, (f"{note}; " if note else "") + f"exit {rc}, review {review['verdict']}"))
        alog.write(cycle, subject=sid, observations={
            "previous_state": current, "prerequisites": sorted(st.prereqs), "needs_approval": st.needs_approval,
            "approval": note or None, "mode": "execute" if execute else "plan", "exit_code": rc,
            "stage_log": str(log), "review_verdict": review["verdict"]}, decision=new,
            reason=f"exit {rc} -> {new}" + (" (retried next tick)" if new in policy.RETRY_STATES else
                                             " (halted: a person acts)" if new in policy.HALT_STATES else ""),
            rules=[{"rule": "prerequisites done or skipped", "threshold": sorted(st.prereqs), "observed": "all done",
                    "passed": True},
                   {"rule": "execute only with a stage approval or the envelope", "threshold": "signed and within caps",
                    "observed": note or "plan mode", "passed": execute or not (st.needs_approval or st.compute)},
                   {"rule": "stage exit code", "threshold": 0, "observed": rc, "passed": rc == 0}],
            alternatives=["done", "planned", "awaiting_approval", "retry next tick", "halt"],
            inputs=[campaign_yaml, log, output_dir / "agents" / "state.json"],
            actions=[f"ran {sid} in {'execute' if execute else 'plan'} mode", f"state set to {new}"]
            + ([f"approval request drafted for {sid}"] if new == "awaiting_approval" and not note.startswith("approved")
               else []),
            pillars=["P5", "P10"] if st.needs_approval else ["P10"])
    waiting = {r[0]: r[2] for r in report if r[1] == "waiting"}
    alog.write(cycle, subject="tick summary", observations={
        "states": {r[0]: r[1] for r in report}, "waiting_on": waiting},
        decision="tick complete", reason=f"{sum(r[1] == 'done' for r in report)} done, {len(waiting)} waiting, "
                                         f"{sum(r[1] in policy.HALT_STATES for r in report)} halted")
    state.save()
    stage_agents.report(output_dir, campaign, cycle)
    return report


def _submitted_job_ids(log_text: str) -> list[str]:
    import re
    matches = re.findall(r"(?:submitted(?: job)?|\bjob(?: id)?)\s*[:=]?\s*(?:\[?)(\d{5,})(?:\]?)", log_text,
                         re.IGNORECASE)
    return list(dict.fromkeys(matches))


def _record_job(output_dir: Path, sid: str, job_ids: list[str], note: str = "",
                reservation_id: str = "") -> None:
    import json
    path = Path(output_dir) / "agents" / "jobs.json"
    rows = json.loads(path.read_text()) if path.is_file() else {}
    rows[sid] = {"job_ids": job_ids, "reservation_keys": [reservation_id] if reservation_id else [],
                 "status": "submitted", "note": note}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")


def _poll_jobs(output_dir: Path, sid: str) -> tuple[str, str]:
    import json
    path = Path(output_dir) / "agents" / "jobs.json"
    rows = json.loads(path.read_text()) if path.is_file() else {}
    jobs = rows.get(sid, {}).get("job_ids", [])
    if not jobs:
        return "failed", f"no Slurm job IDs recorded for submitted stage {sid}"
    states = []
    for job in jobs:
        result = subprocess.run(["sacct", "-X", "-n", "-P", "-j", str(job),
                                 "--format=State,ElapsedRaw,AllocNodes"],
                                capture_output=True, text=True, check=False)
        if result.returncode:
            return "submitted", f"waiting for sacct job {job}: {result.stderr.strip()}"
        allocations = []
        for line in result.stdout.splitlines():
            if not line.strip():
                continue
            fields = line.strip().split("|")
            if len(fields) != 3:
                return "submitted", f"waiting for sacct timing for job {job}"
            state, elapsed, nodes = fields
            try:
                allocations.append({"state": state.split("+", 1)[0].upper(),
                                    "wall_seconds": int(elapsed), "nodes": int(nodes)})
            except ValueError:
                return "submitted", f"waiting for sacct timing for job {job}"
        if not allocations:
            return "submitted", f"job {job} is not yet visible in sacct"
        states.extend(row["state"] for row in allocations)
        if not any(row["state"] in {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED",
                                      "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "RESIZING", "SIGNALING",
                                      "STAGE_OUT"} for row in allocations):
            timing = Path(output_dir) / "agents" / "performance" / "slurm" / sid / f"{job}.json"
            timing.parent.mkdir(parents=True, exist_ok=True)
            if not timing.exists():
                timing.write_text(json.dumps({"stage": sid, "job_id": str(job), "allocations": allocations,
                                              "node_hours": sum(row["wall_seconds"] * row["nodes"] / 3600
                                                                for row in allocations)}, indent=2) + "\n")
    active = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "REQUEUED", "REQUEUE_HOLD",
              "REQUEUE_FED", "RESIZING", "SIGNALING", "STAGE_OUT"}
    if any(item in active for item in states):
        return "running", f"Slurm jobs {jobs} states: {states}"
    if all(item == "COMPLETED" for item in states):
        return "completed", f"Slurm jobs {jobs} completed"
    return "failed", f"Slurm jobs {jobs} ended in states {states}"


BUDGET_WAIT = "waiting for budget: "


def _topological_order(campaign: graph.Campaign) -> list[str]:
    """Preserve declaration order where possible while running every producer before its consumers."""
    remaining = set(campaign.order)
    done: set[str] = set()
    order = []
    while remaining:
        ready_ids = [sid for sid in campaign.order
                     if sid in remaining and campaign.stages[sid].prereqs <= done]
        if not ready_ids:
            cycle = sorted(remaining)
            raise ValueError(f"campaign dependency cycle among stages: {cycle}")
        order.extend(ready_ids)
        done.update(ready_ids)
        remaining.difference_update(ready_ids)
    return order


def _execute_decision(st: graph.Stage, output_dir: Path, plan_only: bool, current: str):
    if plan_only:
        return False, {}, ""
    if not (st.needs_approval or st.compute):
        return False, {}, ""
    # Plan first, then execute on a later tick under a stage approval or the campaign envelope.
    if current not in ("awaiting_approval", "planned"):
        return False, {}, ""
    auth = approvals.Authority(output_dir)
    try:
        own = approvals.load(output_dir, st.id)
    except approvals.ApprovalError:
        own = None
    if own is not None:
        left = own.max_node_hours - auth.ledger.used(st.id)
        if left <= 1e-9:
            return False, {}, f"approval budget of {own.max_node_hours} node-hours is used"
        try:
            auth.reserve(st.id, f"stage-{st.id}-{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S}", left)
        except approvals.ApprovalError as exc:
            return False, {}, f"{BUDGET_WAIT}{exc}"
        extra = {"MATSIM_MAX_NODE_HOURS": f"{left:g}", "ACCOUNT": own.account,
                 "BUDGET_RESERVATION_ID": str(own.ledger_job or ""),
                 "BUDGET_RESERVED": "1", "BUDGET_NODE_HOURS": f"{left:g}"}
        if own.reservation:
            extra["RESERVATION"] = str(own.reservation)
        return True, extra, \
            f"approved by {own.approved_by} ({left:g} node-hours reserved, counted in the envelope)"
    if st.outside_envelope:
        return False, {}, f"{st.id} is outside the envelope: it needs agents/approvals/{st.id}.yaml"
    if st.node_hours is None:
        return False, {}, f"{st.id} declares no node_hours in campaign.yaml, so the envelope cannot cover it"
    try:
        env = auth.reserve(st.id, f"stage-{st.id}-{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S}", st.node_hours,
                           jobs=int(st.raw.get("slurm_jobs", 1)))
    except approvals.ApprovalError as exc:
        return False, {}, f"{BUDGET_WAIT}{exc}"
    extra = {"MATSIM_MAX_NODE_HOURS": f"{st.node_hours:g}", "ACCOUNT": env.account,
             "BUDGET_RESERVED": "1", "BUDGET_NODE_HOURS": f"{st.node_hours:g}",
             "BUDGET_RESERVATION_ID": str(env.ledger_job or "")}
    if env.reservation:
        extra["RESERVATION"] = str(env.reservation)
    return True, extra, f"approved by {env.approved_by} (envelope, {st.node_hours:g} node-hours reserved)"


def status(campaign_yaml: Path, output_dir: Path) -> list[tuple[str, str, str]]:
    campaign = graph.load(campaign_yaml)
    state = State(output_dir)
    rows = []
    for sid in campaign.order:
        entry = state.stage(sid)
        ok, why = ready(campaign, state, sid)
        rows.append((sid, entry["state"], entry.get("note") or ("ready" if ok else why)))
    return rows
