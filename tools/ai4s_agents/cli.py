"""`python -m ai4s_agents <campaign.yaml> [filters] [--json|--jsonl|--html OUT]` (read-only)."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import AUTHORITIES, STATES, TYPES, WHERES
from . import overview, slurm, textview


def _csv(name: str, valid: tuple[str, ...]):
    def parse(text: str) -> set[str]:
        vals = {v.strip() for v in text.split(",") if v.strip()}
        bad = sorted(vals - set(valid))
        if bad:
            raise argparse.ArgumentTypeError(f"--{name}: unknown {', '.join(bad)}; valid: {', '.join(valid)}")
        return vals
    return parse


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ai4s_agents", description="Read-only overview of campaign agents: what runs, where, in which state.")
    p.add_argument("campaign", type=Path, help="campaigns/<name>/campaign.yaml")
    p.add_argument("--type", dest="types", type=_csv("type", TYPES), help=f"filter by agent type: {','.join(TYPES)}")
    p.add_argument("--where", dest="wheres", type=_csv("where", WHERES), help=f"filter by placement: {','.join(WHERES)}")
    p.add_argument("--state", dest="states", type=_csv("state", STATES), help=f"filter by state: {','.join(STATES)}")
    p.add_argument("--stage", dest="stages", type=lambda t: {v for v in t.split(",") if v}, help="filter by stage id(s)")
    p.add_argument("--run-dir", type=Path, help="run directory: reads agents.jsonl, telemetry/<jobid>/*.jsonl, outcome.json (read-only)")
    p.add_argument("--no-slurm", action="store_true", help="do not call squeue/sacct (declared agents and stage plan only)")
    p.add_argument("--squeue-file", type=Path, help="read squeue output (format: ai4s_agents.slurm.SQUEUE_FORMAT) from a file instead of running squeue")
    p.add_argument("--sacct-file", type=Path, help="read sacct output from a file instead of running sacct")
    p.add_argument("--since-days", type=int, default=1, help="sacct window for finished jobs (default 1)")
    p.add_argument("--job-map", action="append", default=[], metavar="NAME=STAGE", help="map a Slurm job name to a stage id (repeatable)")
    p.add_argument("--node-hour-cap", type=float, default=None, help="campaign node-hour cap for the burn bar (env AI4S_NODE_HOUR_CAP)")
    p.add_argument("--now", help="fixed UTC time YYYY-MM-DDTHH:MM:SSZ (tests and samples)")
    p.add_argument("--wide", action="store_true", help="do not truncate the intent column")
    p.add_argument("--html", type=Path, metavar="OUT", help="also write a self-contained HTML report (inline CSS/SVG/JS, no network) here")
    p.add_argument("--sample-from", type=Path, metavar="DIR", help="with --html: add a clearly labelled SAMPLE section built from a fixture dir "
                   "(squeue.txt, sacct.txt, now.txt, run/, optional job-map.txt of NAME=STAGE lines; UTC times), e.g. tools/ai4s_validate/tests/fixtures/agents")
    out = p.add_mutually_exclusive_group()
    out.add_argument("--json", action="store_true", help="print the whole overview as JSON")
    out.add_argument("--jsonl", action="store_true", help="print the (filtered) rows as agents.jsonl lines")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    now = datetime.strptime(a.now, overview.UTC_FMT).replace(tzinfo=timezone.utc) if a.now else datetime.now(timezone.utc)
    cap = a.node_hour_cap if a.node_hour_cap is not None else (float(os.environ["AI4S_NODE_HOUR_CAP"]) if os.environ.get("AI4S_NODE_HOUR_CAP") else None)
    if cap is None:  # the campaign's own node_hour_cap (the launcher exports the same value as AI4S_NODE_HOUR_CAP)
        try:
            raw = (yaml.safe_load(a.campaign.read_text()) or {}).get("node_hour_cap")
            cap = float(raw) if raw is not None else None
        except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError):
            cap = None
    jobs: list[dict] = []
    problems: list[str] = []
    live = a.squeue_file or a.sacct_file
    if a.squeue_file or a.sacct_file:
        q = slurm.parse_squeue(a.squeue_file.read_text()) if a.squeue_file else []
        f = slurm.parse_sacct(a.sacct_file.read_text()) if a.sacct_file else []
        jobs = slurm.merge_jobs(q, f)
    elif not a.no_slurm:
        jobs, problems = slurm.fetch(os.environ.get("USER") or getpass.getuser(), a.since_days)
    job_map = dict(kv.split("=", 1) for kv in a.job_map if "=" in kv)
    try:
        ov = overview.build(a.campaign, jobs=jobs, run_dir=a.run_dir, now=now, node_cap=cap, job_map=job_map,
                            slurm_problems=problems if (live or not a.no_slurm) else None)
    except (OSError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if a.html:
        from . import htmlview
        sample, snow = None, None
        if a.sample_from:
            from datetime import timezone as _tz
            fx = a.sample_from
            snow = datetime.strptime((fx / "now.txt").read_text().strip(), overview.UTC_FMT).replace(tzinfo=_tz.utc)
            sjobs = slurm.merge_jobs(slurm.parse_squeue((fx / "squeue.txt").read_text(), _tz.utc), slurm.parse_sacct((fx / "sacct.txt").read_text(), _tz.utc))
            sjm = dict(job_map)
            if (fx / "job-map.txt").is_file():  # fixture job names -> stages of the campaign, one NAME=STAGE per line
                sjm.update(kv.strip().split("=", 1) for kv in (fx / "job-map.txt").read_text().splitlines() if "=" in kv)
            sample = overview.build(a.campaign, jobs=sjobs, run_dir=fx / "run", now=snow, node_cap=100.0, job_map=sjm, sample_label=f"SAMPLE fixtures: {fx.name}")
        a.html.write_text(htmlview.render(ov, now, sample, "Sample section node-hour cap is invented (100)." if sample else None, snow), encoding="utf-8")
    rows = overview.apply_filters(ov["rows"], a.types, a.wheres, a.states, a.stages)
    if a.json:
        json.dump({**ov, "rows": rows, "filters": {"type": sorted(a.types or []), "where": sorted(a.wheres or []), "state": sorted(a.states or [])},
                   "summary": overview.summarize(rows)}, sys.stdout, indent=2)
        print()
    elif a.jsonl:
        for r in rows:
            print(json.dumps(r, sort_keys=True))
    else:
        sys.stdout.write(textview.render(ov, now, a.types, a.wheres, a.states, a.stages, a.wide))
    return 0
