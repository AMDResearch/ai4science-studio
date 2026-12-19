"""Build the agent overview: rows (agent-event shaped), stage nodes/edges, summary, burn, sources. Pure; takes jobs and run dirs as input."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ai4s_validate import campaign_render as cr
from ai4s_validate.discover import repo_root_from

from . import AUTHORITIES, EVENT_SCHEMA, OVERVIEW_SCHEMA, STATES, TYPES, WHERES
from . import runs, slurm

UTC_FMT = "%Y-%m-%dT%H:%M:%SZ"
HEARTBEAT_STALE_S = 3 * 45  # three missed 45 s heartbeats (tools/hpc/telemetry.sh default)


def parse_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.strptime(ts, UTC_FMT).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def stage_mode(stage: dict) -> str:
    """The launcher's rule (tools/hpc/campaign_launch.sh): explicit mode, else sbatch when compute else login."""
    return stage.get("mode") or ("sbatch" if stage.get("compute") else "login")


def _first_sentence(text: str | None, limit: int = 160) -> str | None:
    if not text:
        return None
    one = re.sub(r"^\s*Guide step \d+[a-z]?:\s*", "", re.sub(r"\s+", " ", text)).strip()
    m = re.match(r"(.+?[.;])(\s|$)", one)
    out = m.group(1) if m else one
    return out if len(out) <= limit else out[: limit - 3].rstrip() + "..."


def _hours(nodes: int | None, seconds: float | None) -> float | None:
    return None if nodes is None or seconds is None else round(nodes * seconds / 3600.0, 3)


def _walltime_s(hhmmss: str | None) -> float | None:
    return slurm.parse_duration(hhmmss)


def _llm_dependency(site: dict, campaign: dict) -> dict[str, Any] | None:
    name = (campaign.get("llm") or {}).get("default")
    b = ((site.get("llm") or {}).get("bindings") or {}).get(name or "")
    if not b:
        return None
    m = re.match(r"([A-Za-z0-9]+)-hosted", b.get("description") or "")
    model = b.get("model")
    return {"kind": "llm", "binding": name, "hosted_by": m.group(1) if m else None,
            "model": model if isinstance(model, str) else (model or {}).get("default"), "verified": b.get("verified")}


def _blank(campaign: str, now: str) -> dict[str, Any]:
    return {"schema": EVENT_SCHEMA, "ts": now, "campaign": campaign, "parent_id": None, "run_id": None, "state": "not-started",
            "slurm_state": None, "start": None, "end": None, "last_heartbeat": None, "waiting_on": None, "dependencies": [],
            "systems": {"walltime_s": None, "walltime_limit_s": None, "node_hours_reserved": None, "node_hours_consumed": None},
            "science": {"artifacts": [], "n_outcomes": None, "converged": None, "n_converged": None, "energy": None},
            "telemetry": {"source": None, "dir": None, "gpu_util_mean": None, "reason": None}}


def _placement(site: str, where: str, **kw: Any) -> dict[str, Any]:
    base = {"site": site, "where": where, "host": None, "hosts": [], "slurm_jobid": None, "partition": None, "account": None, "nodes": None, "gpus": None}
    base.update(kw)
    return base


def stage_states(stages: list[dict], rows: list[dict]) -> dict[str, str]:
    """One state per stage for the DAG: running > queued > latest job (done/failed) > the implicit row's own state; login stages with
    no evidence are `unknown` (not visible to Slurm)."""
    out: dict[str, str] = {}
    for s in stages:
        mine = [r for r in rows if r["stage_id"] == s["id"] and r["origin"] == "stage-job"]
        states = [r["state"] for r in mine]
        if "running" in states:
            out[s["id"]] = "running"
        elif "queued" in states:
            out[s["id"]] = "queued"
        elif mine:
            latest = max(mine, key=lambda r: (r.get("start") or r.get("end") or ""))
            out[s["id"]] = latest["state"]
        elif stage_mode(s) == "login":
            out[s["id"]] = "blocked" if (s.get("blocked")) else "unknown"
        else:
            out[s["id"]] = "unknown"
    return out


def build(campaign_path: Path, *, jobs: list[dict] | None = None, run_dir: Path | None = None, now: datetime | None = None,
          node_cap: float | None = None, job_map: dict[str, str] | None = None, root: Path | None = None,
          slurm_problems: list[str] | None = None, sample_label: str | None = None) -> dict[str, Any]:
    root = root or repo_root_from()
    site, campaign = cr.load_layers(campaign_path, root)
    now = now or datetime.now(timezone.utc)
    now_s = now.strftime(UTC_FMT)
    cname, sname = campaign["name"], site["name"]
    stages = campaign.get("stages", [])
    stage_ids = [s["id"] for s in stages]
    by_stage = {s["id"]: s for s in stages}
    dft_enabled = bool(((campaign.get("resources") or {}).get("dft") or {}).get("enabled"))
    name_map = dict(slurm.DEFAULT_JOB_NAMES.get(cname, {}))
    name_map.update(job_map or {})
    sources: list[dict[str, Any]] = [{"name": "campaign.yaml", "detail": str(campaign_path), "ts": None}]
    problems = list(slurm_problems or [])

    telemetry: dict[str, dict] = {}
    events: dict[str, dict] = {}
    artifacts: dict[Any, dict] = {}
    if run_dir is not None:
        telemetry = runs.read_telemetry(run_dir)
        ev, bad = runs.read_jsonl(run_dir / "agents.jsonl")
        events = runs.latest_events(ev)
        artifacts = runs.find_artifacts(run_dir, stage_ids)
        sources.append({"name": "run-dir", "detail": str(run_dir), "ts": None,
                        "found": {"telemetry_jobs": len(telemetry), "agents_jsonl_agents": len(events), "artifact_groups": len(artifacts)}})
        if bad:
            problems.append(f"agents.jsonl: {bad} unreadable line(s) skipped")
        for jid, t in telemetry.items():
            if t["bad_lines"]:
                problems.append(f"telemetry/{jid}: {t['bad_lines']} unreadable line(s) skipped")
    jobs = list(jobs or [])
    # sacct on Lux records no GPU TRES; Lux jobs are --exclusive, so a job's GPUs = its nodes x the site's devices per node (inferred)
    per_node = ((site.get("node_geometry") or {}).get("devices_per_node"))
    for j in jobs:
        if j.get("gpus") is None and j.get("nodes") and per_node and j.get("source") == "sacct":
            j["gpus"] = int(j["nodes"]) * int(per_node)
    # telemetry-only jobs (finished and outside the sacct window, or no Slurm access): synthesise a job from events.jsonl
    known = {j["jobid"] for j in jobs}
    for jid, t in telemetry.items():
        if jid not in known and t["start"]:
            st = parse_utc(t["start"])
            en = parse_utc(t["end"])
            jobs.append({"jobid": jid, "name": "", "slurm_state": None, "state": "done" if en else "unknown", "partition": None,
                         "nodes": len(t["hosts"]) or None, "gpus": None,
                         "elapsed_s": ((en or now) - st).total_seconds() if st else None, "limit_s": None, "start": t["start"],
                         "end": t["end"], "submit": None, "nodelist": ",".join(t["hosts"]) or None, "reason": None, "exitcode": None, "source": "telemetry"})

    rows: list[dict[str, Any]] = []
    # 1. declared agents (campaign.yaml agents: hooks)
    for d in cr.agents_listing(campaign):
        r = _blank(cname, now_s)
        stage_scoped = d["scope"] == "stage"
        sid = d["stages"][0] if stage_scoped else None
        r.update(agent_id=f"{d['name']}@{sid}" if stage_scoped else d["name"], stage_id=sid, stages=list(d["stages"]), origin="declared",
                 type=d["kind"], intent=d["intent"], authority=d["authority"],
                 placement=_placement(sname, d["placement"]))
        rows.append(r)

    # 2. implicit stage agents: one per matched Slurm job; a not-started row for each compute stage without any job
    matched: dict[str, list[dict]] = {}
    unmatched = 0
    for j in jobs:
        sid = slurm.match_stage(j, stage_ids, name_map, (telemetry.get(j["jobid"]) or {}).get("stage_id"))
        if sid is None:
            unmatched += 1
            continue
        matched.setdefault(sid, []).append(j)
    for s in stages:
        sid = s["id"]
        mode = stage_mode(s)
        intent = _first_sentence(s.get("description"))
        authority = "needs-approval" if s.get("needs_approval") else None
        lim = _walltime_s(s.get("walltime"))
        sj = sorted(matched.get(sid, []), key=lambda j: j.get("start") or j.get("submit") or "")
        if not sj:
            if mode == "login":
                continue
            r = _blank(cname, now_s)
            r.update(agent_id=f"stage:{sid}", stage_id=sid, origin="stage-job", type="science", intent=intent, authority=authority,
                     placement=_placement(sname, "lux_compute", partition=(site.get("scheduler") or {}).get("partition")))
            r["systems"]["walltime_limit_s"] = lim
            if s.get("blocked"):
                r["state"], r["waiting_on"] = "blocked", _first_sentence(s["blocked"], 120)
            elif s.get("requires_flag") and not dft_enabled:
                r["state"], r["waiting_on"] = "blocked", f"{s['requires_flag']} is false"
            elif s.get("needs_approval"):
                r["waiting_on"] = "needs_approval: not submitted"
            rows.append(r)
            continue
        for j in sj:
            r = _blank(cname, now_s)
            tel = telemetry.get(j["jobid"]) or {}
            limit = j.get("limit_s") if j.get("limit_s") is not None else lim
            elapsed = j.get("elapsed_s")
            r.update(agent_id=f"stage:{sid}/{j['jobid']}", parent_id=f"stage:{sid}", stage_id=sid, run_id=j["jobid"], origin="stage-job",
                     type="science", intent=intent, authority=authority, state=j["state"], slurm_state=j["slurm_state"] or None,
                     start=j.get("start") or tel.get("start"), end=j.get("end") or tel.get("end"))
            hosts = tel.get("hosts") or ([h for h in (j.get("nodelist") or "").split(",") if h and not h.startswith("(")])
            r["placement"] = _placement(sname, "lux_compute", host=hosts[0] if hosts else None, hosts=hosts, slurm_jobid=j["jobid"],
                                        partition=j.get("partition"), nodes=j.get("nodes"), gpus=j.get("gpus"))
            never_ran = j["state"] in ("queued",) or (j["state"] == "failed" and not j.get("start"))
            r["systems"] = {"walltime_s": None if never_ran else elapsed, "walltime_limit_s": limit,
                            "node_hours_reserved": 0.0 if (never_ran and j["state"] != "queued") else _hours(j.get("nodes"), limit),
                            "node_hours_consumed": 0.0 if never_ran else _hours(j.get("nodes"), elapsed)}
            if j["state"] == "queued":
                r["waiting_on"] = j.get("reason") or "scheduler"
            if tel:
                r["last_heartbeat"] = tel.get("last_heartbeat")
                r["telemetry"] = {"source": tel.get("source") if tel.get("source") in ("omnistat", "none") else None, "dir": tel["dir"],
                                  "gpu_util_mean": tel.get("gpu_util_mean"), "reason": tel.get("reason")}
            rows.append(r)

    # science artifacts: per stage when a stage-named dir holds them, else the run-level group goes on the stage-job rows of DFT stages
    for r in rows:
        if r["origin"] != "stage-job":
            continue
        a = artifacts.get(r["stage_id"])
        if a:
            r["science"] = {"artifacts": a["artifacts"][:8], "n_outcomes": a["n_outcomes"], "converged": a["converged"],
                            "n_converged": a["n_converged"], "energy": a["energy"]}

    # 3. agents.jsonl: the latest line per agent_id overrides the synthesised row (or adds one)
    ids = {r["agent_id"]: r for r in rows}
    for aid, e in events.items():
        if e.get("campaign") not in (None, cname):
            continue
        r = ids.get(aid)
        known = r is not None
        if r is None:
            r = _blank(cname, now_s)
            r.update(agent_id=aid, stage_id=e.get("stage_id"), origin=e.get("origin") or "declared", type=e.get("type") or "helper",
                     intent=None, authority=None, placement=_placement(sname, "login"))
            rows.append(r)
            ids[aid] = r
        for k, v in e.items():
            if k in ("placement", "systems", "science", "telemetry") and isinstance(v, dict):
                r[k] = {**r[k], **v}
            elif k == "origin" and known:
                continue  # a campaign.yaml / Slurm row keeps its origin; a monitor line with the same id only adds live state
            elif k in r or k in ("origin", "stages"):
                r[k] = v
    # validity guards: unknown enum values fall back to unknown/helper rather than breaking a view
    for r in rows:
        if r["state"] not in STATES:
            r["state"] = "unknown"
        if r["type"] not in TYPES:
            r["type"] = "helper"
        if r["placement"].get("where") not in WHERES:
            r["placement"]["where"] = "login"
        if r.get("authority") not in AUTHORITIES:
            r["authority"] = None

    sstates = stage_states(stages, rows)
    consumed = sum((r["systems"]["node_hours_consumed"] or 0.0) for r in rows if r["origin"] == "stage-job")
    live = [r for r in rows if r["origin"] == "stage-job" and r["state"] in ("running", "queued")]
    committed = sum(max((r["systems"]["node_hours_reserved"] or 0.0) - (r["systems"]["node_hours_consumed"] or 0.0), 0.0) for r in live)
    burn = {"cap_node_hours": node_cap, "consumed_done": round(sum((r["systems"]["node_hours_consumed"] or 0.0) for r in rows
                                                                        if r["origin"] == "stage-job" and r["state"] in ("done", "failed")), 3),
            "consumed_running": round(sum((r["systems"]["node_hours_consumed"] or 0.0) for r in live if r["state"] == "running"), 3),
            "committed_remaining": round(committed, 3), "consumed_total": round(consumed, 3)}
    if slurm_problems is not None or jobs:
        sources.append({"name": "slurm", "detail": "squeue -h -u $USER; sacct -n -P -X (read-only)" if not sample_label else sample_label, "ts": now_s,
                        "jobs": len(jobs), "unmatched_jobs": unmatched})
    edges = [(s["id"], t) for s in stages for t in (s.get("required_for_next") or []) if t in by_stage]
    dag = [{"id": s["id"], "mode": stage_mode(s), "where": "login" if stage_mode(s) == "login" else "lux_compute", "state": sstates[s["id"]],
            "needs_approval": bool(s.get("needs_approval")), "blocked": bool(s.get("blocked")), "optional": bool(s.get("optional")),
            "description": _first_sentence(s.get("description"), 140)} for s in stages]
    return {"schema": OVERVIEW_SCHEMA, "generated": now_s, "campaign": cname, "site": sname, "sample": sample_label,
            "engine_commit": campaign["engine"]["commit"], "rows": rows, "stages": dag, "edges": edges, "burn": burn,
            "dependencies": [d for d in [_llm_dependency(site, campaign)] if d], "sources": sources, "problems": problems,
            "unmatched_jobs": unmatched}


def row_age_s(r: dict, now: datetime) -> float | None:
    """Seconds since start (running), since end (done/failed), or None. Queued rows have no age (the submit time is not kept in rows)."""
    if r["state"] == "running":
        if r["systems"].get("walltime_s") is not None:
            return r["systems"]["walltime_s"]  # Slurm's own elapsed: no time-zone guesswork
        st = parse_utc(r["start"])
        return max((now - st).total_seconds(), 0.0) if st else None
    if r["state"] in ("done", "failed"):
        en = parse_utc(r["end"])
        return max((now - en).total_seconds(), 0.0) if en else None
    return None


def heartbeat_age_s(r: dict, now: datetime) -> float | None:
    hb = parse_utc(r.get("last_heartbeat"))
    return max((now - hb).total_seconds(), 0.0) if hb else None


def apply_filters(rows: list[dict], types: set[str] | None = None, wheres: set[str] | None = None, states: set[str] | None = None,
                  stages: set[str] | None = None) -> list[dict]:
    out = []
    for r in rows:
        if types and r["type"] not in types:
            continue
        if wheres and r["placement"]["where"] not in wheres:
            continue
        if states and r["state"] not in states:
            continue
        if stages and not (r["stage_id"] in stages or stages & set(r.get("stages") or [])):
            continue
        out.append(r)
    return out


def summarize(rows: list[dict]) -> dict[str, dict[str, int]]:
    def count(key, order):
        c = {k: 0 for k in order}
        for r in rows:
            c[key(r)] = c.get(key(r), 0) + 1
        return {k: v for k, v in c.items() if v}
    return {"type": count(lambda r: r["type"], TYPES), "state": count(lambda r: r["state"], STATES),
            "where": count(lambda r: r["placement"]["where"], WHERES), "total": {"agents": len(rows)}}
