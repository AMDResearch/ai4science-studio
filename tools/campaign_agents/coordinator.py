"""The coordinator: walks the campaign stage graph. Plain code; no LLM decides anything here.

tick: every stage whose prerequisites are done runs once in plan mode. A stage that needs approval runs in execute mode
only when OUTPUT_DIR/agents/approvals/<stage>.yaml exists, is unexpired and still has budget. Stages blocked on an
upstream output are retried on the next tick; stages that need a person stop and are reported.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
from pathlib import Path
from uuid import uuid4

from . import approvals, events, graph, launch, policy, stage_agents
from .agent_log import AgentLog
from .state import Lock, State

MONITORS = ["stage states (agents/state.json)", "stage prerequisites (campaign.yaml)", "stage script exit codes",
            "signed approvals and the node-hour ledger (agents/approvals, ledger.jsonl)"]



def _write_rows(path: Path, rows: dict) -> None:
    # Branch threads read every branch's jobs.json; rename so none sees a truncated file.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    tmp.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)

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
        if current == "waiting_operations":
            current = "planned"
            state.record(sid, state="planned", note="operations pause expired or changed")
        if current == "waiting_capacity":
            current = "planned"
        if sid == "active_learning" and current == "done":
            next_cycle = output_dir / "agents" / "al-agent" / "next-cycle.env"
            if next_cycle.is_file() and "export AL_DECISION=stop" not in next_cycle.read_text():
                current = "planned"
                state.record(sid, state="planned", note="AL agent requested another cycle")
        if current in ("done", "skipped") or current in policy.HALT_STATES:
            report.append((sid, current, state.stage(sid).get("note", "")))
            continue
        if current in ("submitted", "running"):
            if sid == "defect_migration":
                neb_jobs = _advance_neb(output_dir)
                if neb_jobs:
                    jobs_path = output_dir / "agents" / "jobs.json"
                    rows = json.loads(jobs_path.read_text())
                    rows[sid]["job_ids"] = [*rows[sid].get("job_ids", []), *neb_jobs]
                    rows[sid]["status"] = "submitted"
                    _write_rows(jobs_path, rows)
                    events.emit(output_dir, "submitted", stage=sid, job_ids=neb_jobs)
            status, why = _poll_jobs(output_dir, sid)
            if status in ("submitted", "running"):
                state.record(sid, state=status, note=why)
                report.append((sid, status, why))
                continue
            jobs_path = output_dir / "agents" / "jobs.json"
            job_row = json.loads(jobs_path.read_text()).get(sid, {}) if jobs_path.is_file() else {}
            reservations = job_row.get("reservation_keys", [])
            if status in ("failed", "completed"):
                _mark_jobs_ended(output_dir, sid, status)
                rec = events.job_record(output_dir, sid, job_row.get("job_ids", []), end_state=status,
                                        reserved=float(env_reserved) if (env_reserved := job_row.get("node_hours")) else None,
                                        declared=st.node_hours, resubmits=int(job_row.get("resubmits", 0)))
                if rec:
                    from . import lessons
                    lessons.record(output_dir, "operations", "job", stage=sid, outcome=status,
                                   **{k: rec.get(k) for k in ("node_hours_used", "node_hours_reserved",
                                                              "queue_wait_h", "run_h", "resubmits")})
                if status == "failed":
                    events.emit(output_dir, "job_failed", stage=sid, why=why[:300], signature=events.signature(why))
            if status in ("failed", "completed") and _pilots_timed_out_with_work_left(output_dir, sid, why):
                for reservation in reservations:
                    approvals.Authority(output_dir).reconcile_job(
                        sid, reservation, sacct_job=job_row.get("job_ids", []))
                (Path(output_dir) / "active-learning-fanout" / "submitted-jobs.txt").unlink(missing_ok=True)
                state.record(sid, state="planned", note=f"AL pilots ended with shards left; "
                                                        f"new pilots claim the rest: {why}")
                report.append((sid, "planned", f"AL pilots timed out with shards left: {why}"))
                continue
            if status == "failed" and _resubmittable(campaign, output_dir, sid, why):
                state.record(sid, state="planned", note=f"transient Slurm end, resubmitting: {why}")
                report.append((sid, "planned", f"resubmit after {why}"))
                continue
            if status == "completed" and sid == "hpo":
                hpo_env = {**(branch_env or {}), "BUDGET_RESERVED": "1"}
                hpo_jobs, hpo_note = _advance_hpo(campaign_yaml, output_dir, hpo_env)
                if hpo_jobs:
                    all_hpo_jobs = list(dict.fromkeys([*job_row.get("job_ids", []), *hpo_jobs]))
                    _record_job(output_dir, sid, all_hpo_jobs, hpo_note,
                                reservations[0] if reservations else "", nodes=1,
                                node_hours=float(job_row["node_hours"]) if job_row.get("node_hours") else None)
                    state.record(sid, state="submitted", note=hpo_note)
                    report.append((sid, "submitted", hpo_note))
                    continue
                if (hpo_note not in ("HPO winner confirmed; best.env written",
                             "HPO inconclusive; retained branch-update incumbent")
                    or not (Path(output_dir) / "finetune-hpo/best.env").is_file()):
                    state.record(sid, state="failed", note=hpo_note)
                    report.append((sid, "failed", hpo_note))
                    continue
            if status == "failed":
                # Charge what Slurm used and count the failure toward the envelope's max_failed_fraction.
                if reservations:
                    auth = approvals.Authority(output_dir)
                    try:
                        auth.reconcile_job(sid, reservations[0], sacct_job=job_row.get("job_ids", []))
                    except (approvals.ApprovalError, OSError, ValueError) as exc:
                        why = f"{why}; accounting: {exc}"
                    auth.ledger.outcome(sid, reservations[0], ok=False)
                # A failed optional stage is skipped, not a halt: nothing downstream needs it.
                end_state = "skipped" if st.optional else "failed"
                state.record(sid, state=end_state, note=why)
                report.append((sid, end_state, why))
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
            outputs = spec.get("outputs", [])
            if sid == "defect_migration":
                # Only states whose NEB was submitted (both endpoints accepted) can produce a result.
                submitted = {p.parent.name for p in (Path(output_dir) / "neb").glob("*/neb-submitted")}
                if not submitted:
                    why = "no magnetic state reached an NEB: endpoint relaxations not accepted"
                    state.record(sid, state="failed", note=why)
                    report.append((sid, "failed", why))
                    continue
                outputs = [item for item in outputs if Path(item).parts[1] in submitted]
            missing = [item for item in outputs if not (Path(output_dir) / item).exists()]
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
        if sid in ("branch_update", "hpo"):
            label_manifest = Path(output_dir) / "al-labels/manifest.json"
            if label_manifest.is_file() and json.loads(label_manifest.read_text()).get("status") == "no_new_labels":
                note = "No new DFT labels: retain the existing fine-tuned model; no accuracy claim"
                state.record(sid, state="skipped", note=note)
                report.append((sid, "skipped", note))
                continue
        if sid == "pooled_base_model":
            from . import hypotheses, pool
            root = events.campaign_root(Path(output_dir))
            cycle = int(Path(output_dir).resolve().parts[-3].split("-")[1])
            branch_ids = {p.name for p in hypotheses.cycle_dir(root, cycle).glob("H*")
                          if (p / "hypothesis.json").is_file()}
            if set(hypotheses.scores(root, cycle)) != branch_ids:
                report.append((sid, "waiting", "pooled base waits for every branch score"))
                continue
            pool.freeze(root, cycle)
        shared_src = (branch_env or {}).get("CYCLE_SHARED_SOURCE")
        if shared_src and sid in set(ops(campaign).get("cycle_shared_stages") or []):
            new, note = _link_shared_stage(campaign_yaml, Path(shared_src), output_dir, sid)
            state.record(sid, state=new, note=note)
            report.append((sid, new, note))
            continue
        if not plan_only and (st.needs_approval or st.compute):
            from . import operations
            ops_decision = operations.current_decision(events.campaign_root(Path(output_dir)),
                                                       queue_headroom=user_queue_headroom(campaign))
            if ops_decision.get("action") == "pause_submissions":
                note = f"operations pause until {ops_decision['expires_at']}: {ops_decision.get('reason', '')}"
                state.record(sid, state="waiting_operations", note=note)
                report.append((sid, "waiting_operations", note))
                continue
            full, why_full = admission_full(campaign, output_dir)
            if full:
                state.record(sid, state="waiting_capacity", note=why_full)
                report.append((sid, "waiting_capacity", why_full))
                continue
        if not plan_only and st.optional and st.needs_approval and current in ("awaiting_approval", "planned"):
            from . import operations
            choice = operations.decide_optional(campaign.data, output_dir, st, campaign_yaml.parent, use_llm=use_llm)
            if choice["action"] != "run":
                new = "skipped" if choice["action"] == "skip" else current
                state.record(sid, state=new, note=f"supervisor: {choice['reason']}")
                report.append((sid, new, choice["reason"]))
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
        if execute and "mlip" in st.uses and st.raw.get("mode", "login") == "login":
            job = ops(campaign).get("mlip_stage_job") or {}
            wall = str(st.raw.get("walltime") or job.get("walltime", "04:00:00"))
            env_extra.update(STAGE_AS_JOB="1", STAGE_JOB_NODES=str(job.get("nodes", 1)),
                             STAGE_JOB_WALLTIME=wall,
                             STAGE_JOB_TIME_MIN=wall)
        elif execute and st.raw.get("as_job") and st.raw.get("mode", "login") == "login":
            # A long CPU stage runs as its own 1-node job, so the driver does not wait for it.
            wall = str(st.raw.get("walltime", "01:00:00"))
            env_extra.update(STAGE_AS_JOB="1", STAGE_JOB_NODES="1", STAGE_JOB_WALLTIME=wall, STAGE_JOB_TIME_MIN=wall)
        deps = _dependency_jobs(output_dir, st)
        if deps:
            env_extra["SLURM_DEPENDENCY"] = "afterok:" + ":".join(deps)
        if (campaign.data.get("execution_policy", {}).get("allow_unqualified_mlip", False)
                and "mlip" in st.uses and sid != "mlip_qualification"):
            env_extra["ALLOW_UNQUALIFIED_MLIP"] = "1"
        rc, log = launch.run_stage(campaign_yaml, sid, output_dir=output_dir, execute=execute,
                                   env_extra=env_extra, log_dir=output_dir / "agents" / "stage-logs")
        log_text = log.read_text(errors="replace") if log.is_file() else ""
        new = policy.state_for(rc, mode="execute" if execute else "plan", optional=st.optional)
        reservation = env_extra.get("BUDGET_RESERVATION_ID", "")
        submit_limited = execute and not _submitted_job_ids(log_text) and (
            rc == 75 or "AssocMaxSubmitJobLimit" in log_text or "QOSMaxSubmitJobPerUserLimit" in log_text
            or "MaxSubmitJobs headroom" in log_text)
        if submit_limited:
            # A full user queue is a wait, not an error: no signature, or the supervisor would reset the stage.
            if reservation:
                approvals.Ledger(output_dir).release(reservation, f"{sid}: deferred by the submit limit")
            events.emit(output_dir, "submission_deferred", stage=sid, exit_code=rc, log=str(log))
        elif execute and reservation and (rc != 0 or "Batch job submission failed" in log_text):
            # Nothing reached Slurm: free the node-hours, and fail the stage instead of retrying it every tick.
            if not _submitted_job_ids(log_text):
                approvals.Ledger(output_dir).release(reservation, f"{sid}: submission failed (exit {rc})")
                events.emit(output_dir, "submission_refused", stage=sid, exit_code=rc, log=str(log),
                            signature=events.signature(log_text))
                if rc == 0 or new in policy.RETRY_STATES:
                    new = "failed"
                note = f"{note}; submission failed, reservation {reservation} released (see {log})"
        if submit_limited:
            new = "waiting_capacity"
        if execute and (_submitted_job_ids(log_text) or (rc == 0 and new != "failed")):
            job_ids = _submitted_job_ids(log_text)
            if job_ids:
                new = "submitted"
                note = f"submitted Slurm jobs {job_ids}; downstream stages wait for collection"
                events.emit(output_dir, "submitted", stage=sid, job_ids=job_ids,
                            node_hours=env_extra.get("BUDGET_NODE_HOURS"), reservation=reservation or None)
                _record_job(output_dir, sid, job_ids, note,
                            env_extra.get("BUDGET_RESERVATION_ID", ""),
                            nodes=int(env_extra.get("STAGE_JOB_NODES") or st.raw.get("nodes") or 1),
                            node_hours=float(env_extra["BUDGET_NODE_HOURS"]) if env_extra.get("BUDGET_NODE_HOURS") else None)
            elif reservation:
                # Ran on the login node or only prepared inputs: nothing to hold against the envelope.
                approvals.Ledger(output_dir).release(reservation, f"{sid}: finished without a Slurm job")
        if new in policy.HALT_STATES or new == "failed":
            events.emit(output_dir, "stage_failed", stage=sid, exit_code=rc, log=str(log),
                        signature=events.signature(log_text))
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
    matches = re.findall(r"(?:submitted(?: job)?|\bjob(?: id)?)\s*[:=]?\s*(?:\[?['\"]?)(\d{5,})", log_text,
                         re.IGNORECASE)
    # HPO/SCF agents print their submitted ids as a Python list: take every id in it.
    for group in re.findall(r"submitted:\s*\[([^\]]*)\]", log_text, re.IGNORECASE):
        matches += re.findall(r"\d{5,}", group)
    return list(dict.fromkeys(matches))


def _advance_hpo(campaign_yaml: Path, output_dir: Path, branch_env: dict) -> tuple[list[str], str]:
    logs = Path(output_dir) / "agents" / "stage-logs"
    for mode in ("collect", "reruns"):
        rc, log = launch.run_stage(campaign_yaml, "hpo", output_dir=output_dir, execute=True,
                                   env_extra={**branch_env, "HPO_MODE": mode}, log_dir=logs)
        text = log.read_text(errors="replace") if log.is_file() else ""
        if rc != 0:
            return [], f"HPO {mode} exited {rc} (see {log})"
        jobs = _submitted_job_ids(text)
        if jobs:
            return jobs, f"submitted HPO confirmation jobs {jobs}"
    rc, log = launch.run_stage(campaign_yaml, "hpo", output_dir=output_dir, execute=True,
                               env_extra={**branch_env, "HPO_MODE": "best"}, log_dir=logs)
    if rc != 0:
        return [], f"HPO best exited {rc} (see {log})"
    if not (Path(output_dir) / "finetune-hpo/best.env").is_file():
        incumbent = Path(output_dir) / "branch-update/finetune/handoff.env"
        if not incumbent.is_file():
            return [], f"HPO unconfirmed and incumbent handoff missing: {incumbent}"
        handoff = launch._load_handoff(incumbent, dict(os.environ))
        model = handoff.get("MATSIM_HYDRAGNN_LOGDIR")
        checkpoint = handoff.get("MATSIM_HYDRAGNN_CHECKPOINT", "ft_model.pk")
        if not model or not (Path(model) / checkpoint).is_file():
            return [], "HPO unconfirmed and incumbent checkpoint missing"
        root = Path(output_dir) / "finetune-hpo"
        root.mkdir(parents=True, exist_ok=True)
        (root / "best.env").write_text(incumbent.read_text())
        (root / "selection.json").write_text(json.dumps({
            "decision": "retain_incumbent", "reason": "no confirmed improvement",
            "handoff": str(incumbent), "model": model,
        }, indent=2) + "\n")
        return [], "HPO inconclusive; retained branch-update incumbent"
    return [], "HPO winner confirmed; best.env written"


def _record_job(output_dir: Path, sid: str, job_ids: list[str], note: str = "",
                reservation_id: str = "", nodes: int = 1, node_hours: float | None = None) -> None:
    import json
    path = Path(output_dir) / "agents" / "jobs.json"
    rows = json.loads(path.read_text()) if path.is_file() else {}
    prev = rows.get(sid, {})
    rows[sid] = {"job_ids": job_ids, "reservation_keys": [reservation_id] if reservation_id else [],
                 "status": "submitted", "note": note, "resubmits": int(prev.get("resubmits", 0)),
                 "nodes": int(nodes), "node_hours": node_hours}
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_rows(path, rows)


def _advance_neb(output_dir: Path) -> list[str]:
    """Submit each magnetic state's NEB once both of its endpoint relaxations are accepted."""
    submitted = []
    for cmd in sorted((Path(output_dir) / "neb").glob("*/submit-neb.cmd")):
        run_dir = cmd.parent
        marker = run_dir / "neb-submitted"
        summaries = [run_dir / "relax" / role / "summary.json" for role in ("initial", "final")]
        if marker.exists() or not all(p.is_file() and json.loads(p.read_text()).get("accepted") for p in summaries):
            continue
        env = dict(os.environ)
        env_file = run_dir / "submit-neb.env"
        if env_file.is_file():
            env.update(line.split("=", 1) for line in env_file.read_text().splitlines() if "=" in line)
        result = subprocess.run(["bash", "-c", cmd.read_text()], capture_output=True, text=True, env=env, check=False)
        job = result.stdout.strip().split(";")[0]
        if result.returncode or not job.isdigit():
            events.emit(output_dir, "neb_submit_failed", stage="defect_migration", state=run_dir.name,
                        why=(result.stderr or result.stdout)[:300])
            continue
        marker.write_text(job + "\n")
        submitted.append(job)
    return submitted


def _mark_jobs_ended(output_dir: Path, sid: str, status: str) -> None:
    """Record that a stage's Slurm jobs ended, so admission and afterok dependencies stop counting them."""
    path = Path(output_dir) / "agents" / "jobs.json"
    rows = json.loads(path.read_text()) if path.is_file() else {}
    if rows.get(sid, {}).get("status") == "submitted":
        rows[sid]["status"] = status
        _write_rows(path, rows)


def _pilots_timed_out_with_work_left(output_dir: Path, sid: str, why: str) -> bool:
    """AL pilots end at their wall time by design; unfinished shards go to the next pilots, not to a failure."""
    if sid != "active_learning":
        return False
    states = re.findall(r"'([A-Z_]+)(?: BY \d+)?'", why.split("ended in states", 1)[-1])
    clean_exit = why.startswith("Slurm jobs ") and why.endswith(" completed")
    if not clean_exit and (not states or any(s not in ("TIMEOUT", "COMPLETED", "CANCELLED") for s in states)):
        return False
    fanout = Path(output_dir) / "active-learning-fanout"
    plan_path = fanout / "fanout-plan.json"
    if not plan_path.is_file():
        return False
    plan = json.loads(plan_path.read_text())
    total = sum(len(shard["tiers"]) for shard in plan["shards"])
    done = len(list((fanout / "claims").glob("t*-*/done")))
    return done < total


def _poll_jobs(output_dir: Path, sid: str) -> tuple[str, str]:
    import json
    path = Path(output_dir) / "agents" / "jobs.json"
    rows = json.loads(path.read_text()) if path.is_file() else {}
    jobs = rows.get(sid, {}).get("job_ids", [])
    if not jobs:
        return "failed", f"no Slurm job IDs recorded for submitted stage {sid}"
    states = []
    cached = _SACCT_CACHE.get("rows")
    for job in jobs:
        if cached is not None and str(job) in cached:
            result = type("R", (), {"returncode": 0, "stdout": cached[str(job)], "stderr": ""})()
        else:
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
                                                                for row in allocations),
                                              "resources": _sacct_resources(job)}, indent=2) + "\n")
    active = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "REQUEUED", "REQUEUE_HOLD",
              "REQUEUE_FED", "RESIZING", "SIGNALING", "STAGE_OUT"}
    if any(item in active for item in states):
        return "running", f"Slurm jobs {jobs} states: {states}"
    if all(item == "COMPLETED" for item in states):
        return "completed", f"Slurm jobs {jobs} completed"
    return "failed", f"Slurm jobs {jobs} ended in states {states}"


def _seconds(text: str) -> float | None:
    """sacct [D-]HH:MM:SS[.ms] or MM:SS.ms to seconds."""
    if not text:
        return None
    days, _, rest = text.rpartition("-")
    parts = [float(x) for x in rest.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return (int(days) if days else 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def _bytes(text: str) -> float | None:
    m = re.match(r"([\d.]+)([KMGTP]?)", text or "")
    return float(m.group(1)) * 1024 ** "_KMGTP".index(m.group(2) or "_") if m and m.group(1) else None


def _sacct_resources(job) -> dict:
    """CPU time, CPU efficiency, peak memory and GPUs of a finished job, from every step (sacct, no -X)."""
    r = subprocess.run(["sacct", "-n", "-P", "-j", str(job), "--format=JobID,ElapsedRaw,TotalCPU,NCPUS,MaxRSS,AllocTRES,AllocNodes"],
                       capture_output=True, text=True, check=False)
    total_cpu = peak = 0.0
    wall = ncpus = gpus = 0
    for line in r.stdout.splitlines():
        f = line.strip().split("|")
        if len(f) != 7:
            continue
        jid, elapsed, cpu, n, rss, tres, nodes = f
        if "." not in jid:  # allocation line: wall, CPUs and GPUs of the job
            wall, ncpus = int(elapsed or 0), int(n or 0)
            m = re.search(r"gres/gpu(?::[^=,]+)?=(\d+)", tres)
            if m:
                gpus = int(m.group(1))
            else:
                # Lux does not account GPUs as TRES: take them from the submit request.
                line = subprocess.run(["sacct", "-X", "-n", "-P", "-j", str(job), "--format=SubmitLine%2000"],
                                      capture_output=True, text=True, check=False).stdout
                g = re.search(r"--gpus-per-node[= ](\d+)", line)
                gpus = int(g.group(1)) * int(nodes or 1) if g else 0
            total_cpu = _seconds(cpu) or 0.0
        else:
            peak = max(peak, _bytes(rss) or 0.0)
    return {"status": "measured" if wall else "unavailable", "wall_seconds": wall, "cpus": ncpus, "gpus": gpus,
            "cpu_seconds": round(total_cpu, 1),
            "cpu_efficiency": round(total_cpu / (wall * ncpus), 4) if wall and ncpus else None,
            "max_rss_gib": round(peak / 2 ** 30, 3) if peak else None}


BUDGET_WAIT = "waiting for budget: "
_SACCT_CACHE: dict = {}


def ops(campaign: graph.Campaign) -> dict:
    return campaign.data.get("execution_policy") or {}


def release_stranded_reservations(job_ids: list[str]) -> list[str]:
    """Pending jobs tied to a reservation that no longer exists are moved to the normal queue."""
    ids = sorted({str(j) for j in job_ids})
    if not ids:
        return []
    r = subprocess.run(["squeue", "-h", "-t", "PD", "-j", ",".join(ids), "-o", "%i|%v"],
                       capture_output=True, text=True, check=False)
    held = [(j, v) for j, _, v in (line.partition("|") for line in r.stdout.split()) if v and v != "(null)"]
    if not held:
        return []
    active = subprocess.run(["scontrol", "show", "res", "-o"], capture_output=True, text=True, check=False).stdout
    moved = []
    for job, resv in held:
        if f"ReservationName={resv} " not in active + " ":
            if subprocess.run(["scontrol", "update", f"JobId={job}", "Reservation="],
                              capture_output=True, text=True, check=False).returncode == 0:
                moved.append(job)
    return moved


def prefetch_sacct(job_ids: list[str]) -> None:
    """One sacct call for every job of every branch; _poll_jobs reads it instead of one call per job."""
    _SACCT_CACHE.clear()
    ids = sorted({str(j) for j in job_ids})
    if not ids:
        return
    result = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(ids),
                             "--format=JobID,State,ElapsedRaw,AllocNodes"], capture_output=True, text=True, check=False)
    if result.returncode:
        return
    rows: dict[str, str] = {}
    for line in result.stdout.splitlines():
        fields = line.strip().split("|")
        if len(fields) == 4:
            base = fields[0].split("_", 1)[0]
            rows[base] = rows.get(base, "") + "|".join(fields[1:]) + "\n"
    _SACCT_CACHE["rows"] = rows


def _all_jobs_files(output_dir: Path) -> list[Path]:
    root = Path(output_dir)
    for parent in [root, *root.parents]:
        if (parent / "hypotheses").is_dir():
            return sorted(parent.glob("hypotheses/cycle-*/H*/run/agents/jobs.json")) + [parent / "agents" / "jobs.json"]
    return [root / "agents" / "jobs.json"]


def user_queue_headroom(campaign: graph.Campaign) -> bool:
    """True when this user's queue is below the admission cap (max_user_jobs) by at least a tenth."""
    cap = (ops(campaign).get("admission") or {}).get("max_user_jobs")
    if not cap:
        return False
    try:
        out = subprocess.run(["squeue", "--me", "-h", "-o", "%i"], capture_output=True, text=True,
                             timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return len(out.split()) <= int(cap) * 0.9


def admission_full(campaign: graph.Campaign, output_dir: Path) -> tuple[bool, str]:
    """Campaign-wide caps over every branch's submitted jobs (jobs.json rows not yet finished)."""
    caps = ops(campaign).get("admission") or {}
    if not caps:
        return False, ""
    jobs = nodes = 0
    for path in _all_jobs_files(output_dir):
        if not path.is_file():
            continue
        for row in json.loads(path.read_text()).values():
            if row.get("status") == "submitted":
                jobs += len(row.get("job_ids", []))
                nodes += int(row.get("nodes", 1)) * len(row.get("job_ids", []))
    if caps.get("max_jobs") and jobs >= int(caps["max_jobs"]):
        return True, f"admission: {jobs} campaign jobs in flight (max {caps['max_jobs']})"
    if caps.get("max_nodes") and nodes >= int(caps["max_nodes"]):
        return True, f"admission: {nodes} campaign nodes in flight (max {caps['max_nodes']})"
    if caps.get("max_user_jobs"):
        # Other work under the same user counts against the Slurm submit limit too.
        try:
            out = subprocess.run(["squeue", "--me", "-h", "-o", "%i"], capture_output=True, text=True,
                                 timeout=60, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return True, "admission: squeue unavailable; not submitting"
        queued = len(out.split())
        if queued >= int(caps["max_user_jobs"]):
            return True, f"admission: {queued} jobs queued for this user (max {caps['max_user_jobs']})"
    return False, ""


def _resubmittable(campaign: graph.Campaign, output_dir: Path, sid: str, why: str) -> bool:
    cfg = ops(campaign)
    transient = set(cfg.get("resubmit_states") or [])
    if not transient or not any(s in why for s in transient):
        return False
    path = Path(output_dir) / "agents" / "jobs.json"
    rows = json.loads(path.read_text()) if path.is_file() else {}
    row = rows.get(sid, {})
    if int(row.get("resubmits", 0)) >= int(cfg.get("max_resubmits", 0)):
        return False
    row["resubmits"] = int(row.get("resubmits", 0)) + 1
    row["status"] = "resubmitting"
    rows[sid] = row
    _write_rows(path, rows)
    return True


def _dependency_jobs(output_dir: Path, st: graph.Stage) -> list[str]:
    """Slurm jobs of prerequisites still in flight: the stage's jobs queue now with afterok instead of later."""
    path = Path(output_dir) / "agents" / "jobs.json"
    rows = json.loads(path.read_text()) if path.is_file() else {}
    return [j for p in sorted(st.prereqs) if rows.get(p, {}).get("status") == "submitted"
            for j in rows[p].get("job_ids", [])]


def _link_shared_stage(campaign_yaml: Path, source: Path, output_dir: Path, sid: str) -> tuple[str, str]:
    """A cycle-shared stage of a non-source branch: done once the source branch has it, by linking its outputs."""
    src_state = State(source).stage(sid)["state"] if (source / "agents" / "state.json").is_file() else "pending"
    if src_state == "skipped":
        return "skipped", f"cycle-shared: {source.parent.name} skipped {sid}"
    if src_state != "done":
        return "waiting_shared", f"cycle-shared: waits for {source.parent.name} ({sid} {src_state})"
    spec = stage_agents.load_groups(campaign_yaml.parent)[1]["specs"].get(sid, {})
    linked = []
    # Link the declared path only: a shared parent (logs/) would let branches overwrite each other's files.
    for item in spec.get("outputs", []):
        dst, srcp = Path(output_dir) / item, source / item
        if srcp.exists() and not dst.exists() and not dst.is_symlink():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(srcp)
            linked.append(item)
    for env_file in ("finetune/handoff.env", "finetune-ensemble/ensemble.env", "finetune-hpo/best.env"):
        if (source / env_file).is_file() and not (Path(output_dir) / env_file).exists():
            (Path(output_dir) / env_file).parent.mkdir(parents=True, exist_ok=True)
            (Path(output_dir) / env_file).symlink_to(source / env_file)
    return "done", f"cycle-shared: linked {sorted(set(linked)) or 'outputs'} from {source.parent.name}"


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
        # A stage approval is shared by every branch: each run takes only its declared share.
        if st.node_hours is not None:
            left = min(left, st.node_hours)
        try:
            auth.reserve(st.id, f"stage-{st.id}-{uuid4().hex}", left)
        except approvals.ApprovalError as exc:
            return False, {}, f"{BUDGET_WAIT}{exc}"
        extra = {"MATSIM_MAX_NODE_HOURS": f"{left:g}", "ACCOUNT": own.account,
                 "BUDGET_RESERVATION_ID": str(own.ledger_job or ""),
                 "BUDGET_RESERVED": "1", "BUDGET_NODE_HOURS": f"{left:g}"}
        if own.reservation:
            extra["RESERVATION"] = str(own.reservation)
        extra.update(own.resources)
        return True, extra, \
            f"approved by {own.approved_by} ({left:g} node-hours reserved, counted in the envelope)"
    if st.outside_envelope:
        return False, {}, f"{st.id} is outside the envelope: it needs agents/approvals/{st.id}.yaml"
    if st.node_hours is None:
        return False, {}, f"{st.id} declares no node_hours in campaign.yaml, so the envelope cannot cover it"
    try:
        env = auth.reserve(st.id, f"stage-{st.id}-{uuid4().hex}", st.node_hours,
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
