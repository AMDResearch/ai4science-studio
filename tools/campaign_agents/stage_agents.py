"""Stage-group agents, the reviewer, the approval clerk and the reporter.

Plain code gives every verdict; an LLM (optional, llm.roles.<group> / reviewer / reporter) may only add an explanation.
  group agent  (setup, radiation, dft, model, physics, kinetics, classification): after a stage of its group runs, reads
               the stage log and the declared outputs and returns ok / suspicious / failed with the evidence.
  reviewer     re-checks every finished stage before its dependents may start; "failed" holds the dependents.
  clerk        drafts an approval request for a stage waiting for approval (never writes the approval itself).
  reporter     writes the campaign status report from the stage states, reviews and agent logs.
Each writes OUTPUT_DIR/agents/logs/<agent>/cycle-NNN/ (what it monitors, what it observed, decision and why).
"""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import yaml

from .agent_log import AgentLog

GROUP_MONITORS = ["stage exit code and log (agents/stage-logs/<stage>.<mode>.log)",
                  "declared stage outputs (config/stage-agents-lux.yaml)", "required and forbidden log patterns"]
REVIEWER_MONITORS = ["group-agent verdicts", "stage outputs and their age vs the stage run", "agent logs"]
CLERK_MONITORS = ["stages waiting for approval", "stage description and cost notes (campaign.yaml)",
                  "existing approvals and the node-hour ledger"]
REPORTER_MONITORS = ["stage states", "reviews", "agent decision logs"]


def load_groups(campaign_dir: Path) -> tuple[dict, dict]:
    cfg = yaml.safe_load((Path(campaign_dir) / "config" / "stage-agents-lux.yaml").read_text())
    stage_group, specs = {}, {}
    for group, g in cfg["groups"].items():
        for sid, spec in (g.get("stages") or {}).items():
            if sid in stage_group:
                raise ValueError(f"stage {sid} is in groups {stage_group[sid]} and {group}")
            stage_group[sid], specs[sid] = group, spec or {}
    return stage_group, {"specs": specs, "suspicious": cfg.get("suspicious_patterns", [])}


def review_stage(output_dir: Path, sid: str, spec: dict, suspicious: list[str], *, exit_code: int, mode: str,
                 log: Path | None) -> dict:
    """Verdict from evidence only: exit code, required outputs (execute mode), log patterns."""
    text = log.read_text(errors="replace") if log and Path(log).is_file() else ""
    problems, warnings, evidence = [], [], {"exit_code": exit_code, "mode": mode, "log": str(log) if log else None}
    if exit_code not in (0,):
        problems.append(f"exit code {exit_code}")
    if mode == "execute":
        missing = [p for p in spec.get("outputs", []) if not (Path(output_dir) / p).exists()]
        evidence["outputs_missing"] = missing
        problems += [f"output missing: {p}" for p in missing]
    for pat in spec.get("log_must_match", []):
        if text and not re.search(pat, text):
            problems.append(f"log lacks /{pat}/")
    for pat in spec.get("log_must_not_match", []):
        hits = re.findall(pat, text)
        if hits:
            problems.append(f"log contains /{pat}/ ({len(hits)}x)")
    for pat in suspicious:
        n = len(re.findall(pat, text))
        if n:
            warnings.append(f"log mentions {pat} ({n}x)")
    evidence["log_tail"] = text.strip().splitlines()[-5:] if text else []
    verdict = "failed" if problems else ("suspicious" if warnings else "ok")
    return {"stage": sid, "verdict": verdict, "problems": problems, "warnings": warnings, "evidence": evidence}


def explain(campaign_data: dict | None, role: str, review: dict) -> str | None:
    """Optional LLM explanation of a non-ok verdict; failures of the LLM never change the verdict."""
    if campaign_data is None or review["verdict"] == "ok":
        return None
    try:
        from . import llm
        reply = llm.propose_json(campaign_data, role,
                                 "You explain a materials-simulation workflow stage result. Reply with one JSON object "
                                 '{"explanation": "...", "next_step": "..."}. Do not propose physics settings.',
                                 json.dumps(review, default=str))
        return f"{reply.get('explanation', '')} Next: {reply.get('next_step', '')}".strip()
    except Exception as exc:  # noqa: BLE001
        return f"(no LLM explanation: {type(exc).__name__})"


class Reviews:
    def __init__(self, output_dir: Path):
        self.path = Path(output_dir) / "agents" / "reviews.json"
        self.data = json.loads(self.path.read_text()) if self.path.is_file() else {}

    def get(self, sid: str) -> dict | None:
        return self.data.get(sid)

    def put(self, review: dict) -> None:
        self.data[review["stage"]] = review
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n")


def run_group_and_review(output_dir: Path, campaign_dir: Path, cycle: int, sid: str, *, exit_code: int, mode: str,
                         log: Path | None, campaign_data: dict | None = None, use_llm: bool = False) -> dict:
    stage_group, cfg = load_groups(campaign_dir)
    group = stage_group.get(sid)
    if group is None:
        raise ValueError(f"stage {sid} has no group in config/stage-agents-lux.yaml")
    spec = cfg["specs"][sid]
    review = review_stage(output_dir, sid, spec, cfg["suspicious"], exit_code=exit_code, mode=mode, log=log)
    note = explain(campaign_data if use_llm else None, group, review)
    if note:
        review["explanation"] = note
    AgentLog(output_dir, group, GROUP_MONITORS).write(
        cycle, subject=sid, observations={**review["evidence"], "expected_outputs": spec.get("outputs", []),
                                          "problems": review["problems"], "warnings": review["warnings"]},
        decision=review["verdict"],
        reason="; ".join(review["problems"] + review["warnings"]) or "exit 0, expected outputs and log patterns present")
    # The reviewer: only "failed" holds dependents; it also records whether a re-run changed the verdict.
    prev = Reviews(output_dir).get(sid)
    holds = review["verdict"] == "failed"
    AgentLog(output_dir, "reviewer", REVIEWER_MONITORS).write(
        cycle, subject=sid, observations={"group": group, "group_verdict": review["verdict"],
                                          "previous_verdict": prev and prev["verdict"], "explanation": note},
        decision="hold dependents" if holds else "release dependents",
        reason=("group agent found: " + "; ".join(review["problems"])) if holds else
        ("warnings reported, not blocking: " + "; ".join(review["warnings"]) if review["warnings"] else "no problems"))
    review.update(group=group, cycle=cycle, at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    Reviews(output_dir).put(review)
    return review


def draft_approval(output_dir: Path, stage, cycle: int, account_hint: str = "<account>") -> Path:
    """Approval clerk: a request a person reviews and copies to agents/approvals/<stage>.yaml to approve."""
    raw = stage.raw
    d = Path(output_dir) / "agents" / "approval-requests"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{stage.id}.yaml"
    body = {
        "scope": stage.id, "approved_by": "<name: a person fills this in>",
        "approved_on": "<YYYY-MM-DD>", "expires": "<YYYY-MM-DD>", "account": account_hint,
        "max_node_hours": "<number: see the cost note>",
    }
    text = (f"# DRAFT approval request written by the approval clerk (cycle {cycle}). Not an approval.\n"
            f"# To approve: fill in every <...> and copy to {Path(output_dir) / 'agents' / 'approvals' / (stage.id + '.yaml')}\n"
            f"# Stage: {stage.id}  uses: {stage.uses}  compute: {stage.compute}\n"
            + "".join(f"# {line}\n" for line in _wrap(raw.get("description", ""), 110))
            + yaml.safe_dump(body, sort_keys=False))
    path.write_text(text)
    AgentLog(output_dir, "clerk", CLERK_MONITORS).write(
        cycle, subject=stage.id, observations={"uses": stage.uses, "compute": stage.compute,
                                               "description": raw.get("description", "")[:600]},
        decision=f"draft written: {path}", reason="stage is waiting for approval and has no signed approval file")
    return path


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + ([cur] if cur else [])


def report(output_dir: Path, campaign, cycle: int) -> Path:
    """Reporter: campaign status from stage states, reviews and the latest decisions of every agent."""
    from .state import State

    state, reviews = State(output_dir), Reviews(output_dir)
    rows, counts = [], {}
    for sid in campaign.order:
        st = state.stage(sid)["state"]
        rv = reviews.get(sid)
        counts[st] = counts.get(st, 0) + 1
        rows.append(f"| {sid} | {st} | {rv['verdict'] if rv else '-'} | "
                    f"{'; '.join((rv or {}).get('problems', []) + (rv or {}).get('warnings', [])) or ''} |")
    logs = Path(output_dir) / "agents" / "logs"
    latest = []
    for agent_dir in sorted(p for p in logs.iterdir() if p.is_dir()) if logs.is_dir() else []:
        cycles = sorted(p for p in agent_dir.iterdir() if p.is_dir())
        if cycles and (cycles[-1] / "log.jsonl").is_file():
            last = json.loads((cycles[-1] / "log.jsonl").read_text().splitlines()[-1])
            latest.append(f"- {agent_dir.name} ({cycles[-1].name}): {last['decision']} - {last['reason']}")
    out = Path(output_dir) / "agents" / "report.md"
    from .approvals import Authority
    env = Authority(output_dir).status()
    env_text = ("## Budget envelope\n" + (
        f"- approved by {env['approved_by']}, expires {env['expires']}\n- node-hours: {env['used_or_reserved']} used or "
        f"reserved of {env['total']}, {env['remaining']} remaining\n- caps: {env['caps']}\n" if env else
        "- none signed: only stages with their own approval run\n") + "\n")
    out.write_text(
        f"# Campaign status: {campaign.name}\n\nGenerated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC, "
        f"reporter cycle {cycle}.\n\n" + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) + "\n\n" + env_text +
        "| Stage | State | Review | Notes |\n|---|---|---|---|\n" + "\n".join(rows) + "\n\n## Latest agent decisions\n"
        + ("\n".join(latest) or "- none yet") + "\n")
    AgentLog(output_dir, "reporter", REPORTER_MONITORS).write(
        cycle, subject="campaign report", observations={"states": counts, "n_reviews": len(reviews.data)},
        decision=f"report written: {out}", reason="end of tick")
    return out
