"""The coordinator: walks the campaign stage graph. Plain code; no LLM decides anything here.

tick: every stage whose prerequisites are done runs once in plan mode. A stage that needs approval runs in execute mode
only when OUTPUT_DIR/agents/approvals/<stage>.yaml exists, is unexpired and still has budget. Stages blocked on an
upstream output are retried on the next tick; stages that need a person stop and are reported.
"""
from __future__ import annotations

from pathlib import Path

from . import approvals, graph, launch, policy
from .state import State


def ready(campaign: graph.Campaign, state: State, sid: str) -> tuple[bool, str]:
    st = campaign.stages[sid]
    if st.blocked:
        return False, f"declared blocked: {st.blocked}"
    if st.script is None:
        return False, "no script (TODO in campaign.yaml)"
    if st.requires_flag and not campaign.flag(st.requires_flag):
        return False, f"{st.requires_flag} is false"
    waiting = [p for p in sorted(st.prereqs) if state.stage(p)["state"] not in ("done", "skipped")]
    if waiting:
        return False, "waits for " + ", ".join(waiting)
    return True, ""


def tick(campaign_yaml: Path, output_dir: Path, *, plan_only: bool = False) -> list[tuple[str, str, str]]:
    campaign = graph.load(campaign_yaml)
    state = State(output_dir)
    report = []
    for sid in campaign.order:
        st = campaign.stages[sid]
        current = state.stage(sid)["state"]
        if current in ("done", "skipped") or current in policy.HALT_STATES:
            report.append((sid, current, state.stage(sid).get("note", "")))
            continue
        ok, why = ready(campaign, state, sid)
        if not ok:
            report.append((sid, "waiting", why))
            continue
        execute, env_extra, note = _execute_decision(st, output_dir, plan_only, current)
        rc, log = launch.run_stage(campaign_yaml, sid, output_dir=output_dir, execute=execute,
                                   env_extra=env_extra, log_dir=output_dir / "agents" / "logs")
        new = policy.state_for(rc, mode="execute" if execute else "plan", optional=st.optional)
        if new == "planned" and not st.needs_approval and not st.compute:
            new = "done"  # a CPU stage without approval is complete after its default run
        if new == "planned" and st.needs_approval:
            new = "awaiting_approval"
        state.record(sid, state=new, exit_code=rc, mode="execute" if execute else "plan", log=str(log), note=note)
        report.append((sid, new, note or f"exit {rc}, log {log}"))
    state.save()
    return report


def _execute_decision(st: graph.Stage, output_dir: Path, plan_only: bool, current: str):
    if plan_only:
        return False, {}, ""
    if not (st.needs_approval or st.compute):
        return False, {}, ""
    # Plan first, then execute on a later tick once a person has signed the approval.
    if current not in ("awaiting_approval", "planned"):
        return False, {}, ""
    try:
        appr = approvals.load(output_dir, st.id)
    except approvals.ApprovalError as exc:
        return False, {}, str(exc)
    if approvals.Ledger(output_dir).used(st.id) >= appr.max_node_hours:
        return False, {}, f"approval budget of {appr.max_node_hours} node-hours is used"
    return True, {"MATSIM_MAX_NODE_HOURS": f"{appr.max_node_hours:g}", "ACCOUNT": appr.account}, f"approved by {appr.approved_by}"


def status(campaign_yaml: Path, output_dir: Path) -> list[tuple[str, str, str]]:
    campaign = graph.load(campaign_yaml)
    state = State(output_dir)
    rows = []
    for sid in campaign.order:
        entry = state.stage(sid)
        ok, why = ready(campaign, state, sid)
        rows.append((sid, entry["state"], entry.get("note") or ("ready" if ok else why)))
    return rows
