"""Terminal view: one table plus summary counts. Plain text, no colour codes (safe in logs and tests)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from . import STATES, TYPES, WHERES
from .overview import apply_filters, heartbeat_age_s, row_age_s, summarize

COLUMNS = ("ID", "TYPE", "INTENT", "WHERE", "STATE", "AGE", "NODES/GPUS", "NODE-H", "HEARTBEAT")


def fmt_dur(sec: float | None) -> str:
    if sec is None:
        return "-"
    sec = int(sec)
    if sec < 90:
        return f"{sec}s"
    if sec < 5400:
        return f"{sec // 60}m"
    if sec < 172800:
        h, m = divmod(sec // 60, 60)
        return f"{h}h{m:02d}m"
    return f"{sec // 86400}d{(sec % 86400) // 3600}h"


def fmt_nodes_gpus(r: dict) -> str:
    p = r["placement"]
    if p.get("nodes") is None and p.get("gpus") is None:
        return "-"
    return f"{p['nodes'] if p.get('nodes') is not None else '?'}/{p['gpus'] if p.get('gpus') is not None else '?'}"


def fmt_node_hours(r: dict) -> str:
    s = r["systems"]
    c, res = s.get("node_hours_consumed"), s.get("node_hours_reserved")
    if c is None and res is None:
        return "-"
    return f"{c:.1f}/{res:.1f}" if c is not None and res is not None else (f"{c:.1f}/-" if c is not None else f"-/{res:.1f}")


def fmt_heartbeat(r: dict, now: datetime) -> str:
    age = heartbeat_age_s(r, now)
    if age is None:
        return "-"
    return f"{fmt_dur(age)} ago" + (" (stale)" if r["state"] == "running" and age > 135 else "")


def table_rows(rows: list[dict], now: datetime, width: int | None = 44) -> list[list[str]]:
    out = []
    for r in rows:
        intent = r.get("intent") or "-"
        if width and len(intent) > width:
            intent = intent[: width - 3] + "..."
        state = r["state"] + (f" ({r['waiting_on']})" if r.get("waiting_on") and width is None else "")
        out.append([r["agent_id"], r["type"], intent, r["placement"]["where"], state, fmt_dur(row_age_s(r, now)), fmt_nodes_gpus(r),
                    fmt_node_hours(r), fmt_heartbeat(r, now)])
    return out


def _counts(title: str, counts: dict[str, int]) -> str:
    return f"{title}: " + (", ".join(f"{k} {v}" for k, v in counts.items()) if counts else "none")


def render(ov: dict[str, Any], now: datetime, types: set[str] | None = None, wheres: set[str] | None = None, states: set[str] | None = None,
           stages: set[str] | None = None, wide: bool = False) -> str:
    allrows = ov["rows"]
    rows = apply_filters(allrows, types, wheres, states, stages)
    lines = []
    flt = [f"{k}={','.join(sorted(v))}" for k, v in (("type", types), ("where", wheres), ("state", states), ("stage", stages)) if v]
    sample = f"  [{ov['sample']}]" if ov.get("sample") else ""
    lines.append(f"Agent overview: campaign {ov['campaign']} on {ov['site']}, generated {ov['generated']}{sample}")
    lines.append(f"{len(rows)} of {len(allrows)} agents shown" + (f" (filter: {' '.join(flt)})" if flt else ""))
    tab = [list(COLUMNS)] + table_rows(rows, now, None if wide else 44)
    widths = [max(len(row[i]) for row in tab) for i in range(len(COLUMNS))]
    for i, row in enumerate(tab):
        lines.append("  ".join(c.ljust(widths[j]) for j, c in enumerate(row)).rstrip())
        if i == 0:
            lines.append("  ".join("-" * w for w in widths))
    if not rows:
        lines.append("(no agents match)")
    summ = summarize(rows)
    lines.append("")
    lines.append(_counts("by type ", summ["type"]))
    lines.append(_counts("by state", summ["state"]))
    lines.append(_counts("by where", summ["where"]))
    b = ov["burn"]
    cap = f" of cap {b['cap_node_hours']:g}" if b.get("cap_node_hours") else " (no cap set: pass --node-hour-cap)"
    lines.append(f"node-hours: {b['consumed_total']:.1f} consumed{cap}; {b['committed_remaining']:.1f} more committed by queued/running jobs")
    for d in ov["dependencies"]:
        lines.append(f"depends on: {d['kind']} endpoint '{d['binding']}'" + (f" hosted by {d['hosted_by']}" if d.get("hosted_by") else "") + " (dependency, not a placement)")
    for p in ov["problems"]:
        lines.append(f"warning: {p}")
    lines.append("sources: " + "; ".join(f"{s['name']}" + (f" ({s['detail']})" if s["name"] != "campaign.yaml" else "") for s in ov["sources"]))
    return "\n".join(lines) + "\n"
