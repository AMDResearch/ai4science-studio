"""Read-only Slurm access: parse squeue/sacct text, map jobs to campaign stages.

Only `squeue` and `sacct` are ever executed (see `_readonly`). Parsers take text so tests use fixtures instead of a cluster.
"""

from __future__ import annotations

import re
import subprocess
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any, Callable

SQUEUE_FORMAT = "%i|%j|%T|%P|%D|%b|%M|%l|%S|%V|%N|%R"
SQUEUE_FIELDS = ("jobid", "name", "state", "partition", "nodes", "gres", "elapsed", "limit", "start", "submit", "nodelist", "reason")
SACCT_FORMAT = "JobID,JobName,State,Partition,AllocNodes,AllocTRES,Elapsed,Timelimit,Start,End,NodeList,ExitCode"
SACCT_FIELDS = ("jobid", "name", "state", "partition", "nodes", "tres", "elapsed", "limit", "start", "end", "nodelist", "exitcode")

_ALLOWED = {"squeue", "sacct"}

# job name (as set by the campaign's job scripts: `#SBATCH -J`) -> stage id, per campaign. Extend with --job-map name=stage.
DEFAULT_JOB_NAMES = {
    # the hand-run kconv and 1,024-atom jobs belong to no stage (dropped from the campaign 2026-12-15); they are counted as unmatched jobs
    "w-alloy-lux": {},
}


def to_state(slurm_state: str | None) -> str:
    """Slurm state -> overview state (running|queued|done|failed|unknown); the raw state is kept alongside."""
    s = (slurm_state or "").split()[0].rstrip("+").upper() if slurm_state else ""
    if s in ("RUNNING", "COMPLETING", "CONFIGURING", "RESIZING", "SIGNALING", "STAGE_OUT"):
        return "running"
    if s in ("PENDING", "REQUEUED", "REQUEUE_HOLD", "SUSPENDED", "RESV_DEL_HOLD", "REQUEUE_FED"):
        return "queued"
    if s == "COMPLETED":
        return "done"
    if s in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "CANCELLED", "PREEMPTED", "REVOKED", "SPECIAL_EXIT"):
        return "failed"
    return "unknown"


def parse_duration(text: str | None) -> float | None:
    """Slurm [D-]HH:MM:SS / MM:SS / SS (also with .fraction) to seconds; UNLIMITED/INVALID/blank -> None."""
    if not text:
        return None
    t = text.strip()
    if not t or t.upper() in ("UNLIMITED", "INVALID", "N/A", "NONE", "PARTITION_LIMIT", "(NULL)"):
        return None
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        if not d.isdigit():
            return None
        days = int(d)
    parts = t.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if len(nums) > 3:
        return None
    while len(nums) < 3:
        nums.insert(0, 0.0)  # "MM:SS" -> [0, MM, SS]; "SS" -> [0, 0, SS]
    h, m, s = nums
    return days * 86400 + h * 3600 + m * 60 + s


def parse_time(text: str | None, tz: tzinfo | None = None) -> str | None:
    """Slurm local timestamp (YYYY-MM-DDTHH:MM:SS) -> UTC ISO `...Z`; N/A/Unknown -> None. `tz` defaults to the machine's local zone."""
    if not text or text.strip() in ("N/A", "Unknown", "None", "(null)", ""):
        return None
    try:
        naive = datetime.strptime(text.strip(), "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None
    aware = naive.replace(tzinfo=tz) if tz is not None else naive.astimezone()
    return aware.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _gpus(gres: str | None, nodes: int | None, per_node: bool) -> int | None:
    """Total GPUs from a gres/TRES string such as `gres:gpu:8`, `gpu:mi355x:8` (per node) or `gres/gpu=16` (total)."""
    if not gres:
        return None
    m = re.search(r"gpu(?::[A-Za-z0-9_]+)?[:=](\d+)", gres)
    if not m:
        return None
    n = int(m.group(1))
    return n * (nodes or 1) if per_node else n


def _rows(text: str, fields: tuple[str, ...]) -> list[dict[str, str]]:
    out = []
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        cols = line.rstrip("\n").split("|")
        if len(cols) < len(fields):
            continue
        out.append(dict(zip(fields, (c.strip() for c in cols))))
    return out


def _job(raw: dict[str, str], source: str, tz: tzinfo | None) -> dict[str, Any]:
    nodes = int(raw["nodes"]) if raw.get("nodes", "").isdigit() else None
    state = raw.get("state", "")
    state_word = state.split()[0] if state else ""
    per_node = source == "squeue"
    return {
        "jobid": raw["jobid"], "name": raw.get("name", ""), "slurm_state": state_word.rstrip("+"), "state": to_state(state_word),
        "partition": raw.get("partition") or None, "nodes": nodes,
        "gpus": _gpus(raw.get("gres") if per_node else raw.get("tres"), nodes, per_node),
        "elapsed_s": parse_duration(raw.get("elapsed")), "limit_s": parse_duration(raw.get("limit")),
        "start": parse_time(raw.get("start"), tz), "end": parse_time(raw.get("end"), tz),
        "submit": parse_time(raw.get("submit"), tz),
        "nodelist": raw.get("nodelist") or None,
        "reason": (raw.get("reason") or None) if source == "squeue" else None,
        "exitcode": raw.get("exitcode") or None, "source": source,
    }


def parse_squeue(text: str, tz: tzinfo | None = None) -> list[dict[str, Any]]:
    """`squeue -h -o SQUEUE_FORMAT` text -> jobs. Pending jobs have start N/A (or an estimate): `start` is dropped for them."""
    jobs = [_job(r, "squeue", tz) for r in _rows(text, SQUEUE_FIELDS)]
    for j in jobs:
        if j["state"] == "queued":
            j["start"] = None
    return jobs


def parse_sacct(text: str, tz: tzinfo | None = None) -> list[dict[str, Any]]:
    """`sacct -n -P -X -o SACCT_FORMAT` text -> jobs (allocations only, no steps)."""
    jobs = [_job(r, "sacct", tz) for r in _rows(text, SACCT_FIELDS) if re.fullmatch(r"\d+(_\d+)?", r["jobid"])]
    for j in jobs:
        if j["state"] == "failed" and j["slurm_state"].startswith("CANCELLED") and j["start"] is None:
            j["slurm_state"] = "CANCELLED"  # cancelled while pending: never ran
    return jobs


def merge_jobs(live: list[dict], finished: list[dict]) -> list[dict]:
    """squeue wins over sacct for the same job id (it is the fresher view)."""
    seen = {j["jobid"] for j in live}
    return list(live) + [j for j in finished if j["jobid"] not in seen]


def _readonly(cmd: list[str]) -> list[str]:
    if cmd[0] not in _ALLOWED:
        raise ValueError(f"refusing to run {cmd[0]!r}: the overview only runs {sorted(_ALLOWED)}")
    return cmd


def fetch(user: str, since_days: int = 3, runner: Callable[..., Any] = subprocess.run, tz: tzinfo | None = None) -> tuple[list[dict], list[str]]:
    """Run squeue (live) and sacct (finished, last `since_days` days) read-only. Returns (jobs, problems); never raises."""
    problems: list[str] = []
    since = (datetime.now() - timedelta(days=since_days)).strftime("%Y-%m-%d")
    cmds = {
        "squeue": ["squeue", "-h", "-u", user, "-o", SQUEUE_FORMAT],
        "sacct": ["sacct", "-n", "-P", "-X", "-u", user, "-S", since, "-o", SACCT_FORMAT],
    }
    got: dict[str, list[dict]] = {}
    for name, cmd in cmds.items():
        try:
            cp = runner(_readonly(cmd), capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            problems.append(f"{name}: {type(exc).__name__}: {exc}")
            got[name] = []
            continue
        if cp.returncode != 0:
            problems.append(f"{name}: exit {cp.returncode}: {(cp.stderr or '').strip()[:200]}")
            got[name] = []
            continue
        got[name] = (parse_squeue if name == "squeue" else parse_sacct)(cp.stdout, tz)
    return merge_jobs(got["squeue"], got["sacct"]), problems


def match_stage(job: dict, stage_ids: list[str], name_map: dict[str, str], telemetry_stage: str | None = None) -> str | None:
    """Stage id for a job: telemetry stage_id > name map (exact, then `<key>-...`) > job name equals/contains a stage id (`-`/`_` folded). None = not ours."""
    if telemetry_stage in stage_ids:
        return telemetry_stage
    name = job.get("name") or ""
    if name in name_map and name_map[name] in stage_ids:
        return name_map[name]
    for key in sorted(name_map, key=len, reverse=True):  # `walloy-qe1024-retry` belongs to `walloy-qe1024`
        if name.startswith(key + "-") and name_map[key] in stage_ids:
            return name_map[key]
    fold = lambda s: s.lower().replace("-", "_")  # noqa: E731
    exact = [s for s in stage_ids if fold(s) == fold(name)]
    if exact:
        return exact[0]
    contained = sorted((s for s in stage_ids if len(s) >= 6 and fold(s) in fold(name)), key=len, reverse=True)
    return contained[0] if contained else None
