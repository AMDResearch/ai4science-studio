"""Operations supervisor actions beyond pause: job remediation and bounded code repair.

remediate(): Opus picks actions from a fixed menu (cancel jobs of a stage, reset a stage for resubmission, resubmit
jobs stranded on an ended reservation). Code executes them and logs each one; budget holds are released on reset.

repair(): when one error signature repeats, Opus proposes a patch to campaign stage scripts or configs only. The patch
is refused if it touches anything else or a fixed physics key, applied in a scratch worktree, checked (syntax, campaign
validator, the failing stage's own config check), then committed, pushed and synced into the driver worktree.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
from pathlib import Path

from . import events
from .jsonl import append_jsonl

ACTIONS = {"none", "cancel_stage_jobs", "reset_stage", "resubmit_stranded"}
REPAIR_PATHS = re.compile(r"^campaigns/[a-z0-9-]+/(stages|config)/[A-Za-z0-9_.\-/]+$")
MAX_REPAIRS_PER_SIGNATURE = 2
MIN_REPEATS = 3
RUNTIME_FAILURES = {
    "torch_scatter_missing": ("No module named 'torch_scatter'",),
    "torch_scatter_abi": ("CXXABI_1.3.15", "Could not load this library"),
    "mutable_pilot_script": ("unbound variable", "unexpected EOF while looking for matching"),
}


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _runs(root: Path) -> list[Path]:
    return sorted(Path(root).glob("hypotheses/cycle-*/H*/run"))


def _job_ids(run: Path, stage: str) -> list[str]:
    path = run / "agents" / "jobs.json"
    rows = json.loads(path.read_text()) if path.is_file() else {}
    return [str(j) for j in rows.get(stage, {}).get("job_ids", [])]


def _reset(run: Path, stage: str, reason: str, *, preserve_al_claims: bool = False) -> None:
    from .approvals import Ledger
    from .state import State
    ledger = run / "agents" / "ledger.jsonl"
    rows = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()] if ledger.is_file() else []
    released = {r["job"] for r in rows if r["kind"] == "released"}
    for job in {r["job"] for r in rows if r["kind"] == "reserved" and r.get("scope") == stage} - released:
        Ledger(run).release(job, f"supervisor reset: {reason}")
    jobs = run / "agents" / "jobs.json"
    if jobs.is_file():
        data = json.loads(jobs.read_text())
        data.pop(stage, None)
        jobs.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    if stage == "active_learning" and not preserve_al_claims:
        fan = run / "active-learning-fanout"
        if (fan / "claims").is_dir():
            dest = fan / f"claims-reset-{dt.datetime.now():%Y%m%dT%H%M%S}"
            (fan / "claims").rename(dest)
            (fan / "claims").mkdir()
    Ledger(run).reset_failure_window(f"{stage}: {reason}")
    State(run).record(stage, state="planned", note=f"supervisor reset: {reason}")


def _stranded(job_ids: list[str]) -> list[str]:
    if not job_ids:
        return []
    out = subprocess.run(["squeue", "-h", "-t", "PD", "-j", ",".join(job_ids), "-o", "%i|%v"],
                         capture_output=True, text=True, check=False).stdout
    active = subprocess.run(["scontrol", "show", "res", "-o"], capture_output=True, text=True, check=False).stdout
    return [j for j, _, v in (line.partition("|") for line in out.split())
            if v and v != "(null)" and f"ReservationName={v} " not in active + " "]


def _stale_pin(job_ids: list[str], engine: str) -> list[str]:
    """Pending jobs whose working directory is an engine pin worktree other than ``engine``."""
    if not job_ids or not engine:
        return []
    out = subprocess.run(["squeue", "-h", "-t", "PD", "-j", ",".join(job_ids), "-o", "%i|%Z"],
                         capture_output=True, text=True, check=False).stdout
    current = os.path.realpath(engine)
    return [j for j, _, cwd in (line.partition("|") for line in out.split())
            if "matsim-agents-pin-" in os.path.basename(cwd) and os.path.realpath(cwd) != current]


def requeue_stale_pin(root: Path, campaign_data: dict, engine: str) -> list[dict]:
    """After a pin bump, pending jobs still fail the pin check at start: cancel them and replan their stages."""
    done = []
    for run in _runs(root):
        rows = json.loads((run / "agents" / "jobs.json").read_text()) if (run / "agents" / "jobs.json").is_file() else {}
        for stage, row in rows.items():
            if row.get("status") != "submitted":
                continue
            stale = _stale_pin([str(j) for j in row.get("job_ids", [])], engine)
            if stale:
                subprocess.run(["scancel", *stale], check=False)
                _reset(run, stage, f"pending jobs {stale} predate the engine pin {os.path.basename(engine)}")
                done.append({"branch": run.parent.name, "stage": stage, "requeued": stale})
    if done:
        events.emit(root, "supervisor_action", action="requeue_stale_pin", stage=None,
                    reason=f"engine pin {os.path.basename(engine)}", done=done)
    return done


def _runtime_failure(run: Path) -> str | None:
    fan = run / "active-learning-fanout"
    paths = sorted(fan.glob("temperatures/*/agents/*/tier-*/logs/worker-*.log"),
                   key=lambda path: path.stat().st_mtime, reverse=True)[:30]
    paths += sorted((run / "logs").glob("al-t*.err"), key=lambda path: path.stat().st_mtime, reverse=True)[:12]
    text = "\n".join(path.read_text(errors="replace")[-6000:] for path in paths)
    return next((name for name, terms in RUNTIME_FAILURES.items() if any(term in text for term in terms)), None)


def _runtime_ready(engine: str, campaign_dir: Path) -> tuple[bool, str]:
    engine = os.path.realpath(engine)
    python = Path(engine) / ".venv/bin/python"
    if not python.is_file():
        python = Path(engine).parent / "matsim-agents/.venv/bin/python"
    stage = campaign_dir / "stages/active_learning_fanout.sh"
    if not python.is_file() or not stage.is_file():
        return False, "production Python or AL stage script missing"
    syntax = subprocess.run(["bash", "-n", str(stage)], capture_output=True, text=True)
    if syntax.returncode:
        return False, syntax.stderr[-300:]
    env = {**os.environ, "PYTHONPATH": f"{engine}/src", "LD_LIBRARY_PATH": "/sw/lux/gcc/14.4.0/lib64"}
    check = subprocess.run([str(python), "-c", "import torch, torch_scatter"], env=env,
                           capture_output=True, text=True)
    return check.returncode == 0, (check.stderr or check.stdout)[-300:]


def remediate_runtime_failures(root: Path, campaign_dir: Path, engine: str) -> list[dict]:
    """Replan failed AL branches only for verified, allowlisted runtime failures."""
    ready, detail = _runtime_ready(engine, campaign_dir)
    if not ready:
        events.emit(root, "supervisor_action", action="runtime_recovery_blocked", reason=detail)
        return []
    done = []
    for run in _runs(root):
        from .state import Lock, State
        with Lock(run):
            state = State(run)
            if state.stage("active_learning").get("state") != "failed":
                continue
            failure = _runtime_failure(run)
            if failure is None:
                continue
            jobs = _job_ids(run, "active_learning")
            if jobs:
                subprocess.run(["scancel", *jobs], check=False)
            fan = run / "active-learning-fanout"
            stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
            archive = fan / f"runtime-reset-{stamp}"
            archive.mkdir(parents=True, exist_ok=True)
            claims = fan / "claims"
            for claim in list(claims.glob("t*-*")) if claims.is_dir() else []:
                if claim.is_dir() and not (claim / "done").exists():
                    claim.rename(archive / claim.name)
            submitted = fan / "submitted-jobs.txt"
            if submitted.is_file():
                submitted.rename(archive / "submitted-jobs.txt")
            _reset(run, "active_learning", f"verified runtime recovery: {failure}", preserve_al_claims=True)
            done.append({"branch": run.parent.name, "failure": failure, "cancelled": jobs})
    if done:
        events.emit(root, "supervisor_action", action="remediate_runtime_failures", done=done)
    return done


def apply_action(root: Path, action: dict) -> dict:
    """Execute one menu action across the branches it names; returns what was done."""
    kind, stage = action.get("action"), action.get("stage")
    branches = set(action.get("branches") or [])
    reason = str(action.get("reason", ""))[:300]
    done = []
    for run in _runs(root):
        if branches and run.parent.name not in branches:
            continue
        jobs = _job_ids(run, stage) if stage else []
        if kind == "cancel_stage_jobs" and jobs:
            subprocess.run(["scancel", *jobs], check=False)
            done.append({"branch": run.parent.name, "cancelled": jobs})
        elif kind == "reset_stage" and stage:
            if jobs:
                subprocess.run(["scancel", *jobs], check=False)
            _reset(run, stage, reason)
            done.append({"branch": run.parent.name, "reset": stage, "cancelled": jobs})
        elif kind == "resubmit_stranded" and stage:
            stuck = _stranded(jobs)
            if stuck:
                subprocess.run(["scancel", *stuck], check=False)
                _reset(run, stage, f"stranded on an ended reservation: {reason}")
                done.append({"branch": run.parent.name, "resubmitted": stuck})
    events.emit(root, "supervisor_action", action=kind, stage=stage, reason=reason, done=done)
    return {"action": kind, "stage": stage, "done": done}


def remediate(campaign_data: dict, root: Path, campaign_dir: Path) -> list[dict]:
    """One bounded remediation step per new digest."""
    root = Path(root)
    digest_path = root / "ops-digest.json"
    if not digest_path.is_file():
        return []
    digest = json.loads(digest_path.read_text())
    mark = root / "agents" / "operations" / "remediation.json"
    if mark.is_file() and json.loads(mark.read_text()).get("digest_built_at") == digest.get("built_at"):
        return []
    from . import llm
    try:
        reply = llm.propose_json(
            campaign_data, "operations",
            "You supervise this campaign on Slurm and must keep it progressing without a person. From the evidence, "
            "choose up to 3 actions from this menu only: none; cancel_stage_jobs (jobs of a stage that are wasting "
            "nodes, e.g. every shard failing); reset_stage (cancel, release its node-hour holds and resubmit on the "
            "next tick, after the cause is fixed); resubmit_stranded (pending jobs tied to a reservation that has "
            "ended). Name the stage and optionally the branches. Never change physics settings or budgets. "
            'Return JSON {"actions":[{"action":"...","stage":"...","branches":[],"reason":"..."}],"pillars":[ids]}.',
            json.dumps(digest, sort_keys=True, default=str), campaign_dir=campaign_dir)
        actions = [a for a in (reply.get("actions") or [])[:3] if a.get("action") in ACTIONS - {"none"}]
    except Exception as exc:  # noqa: BLE001
        events.emit(root, "supervisor_action", action="none", reason=f"LLM unavailable: {type(exc).__name__}")
        actions = []
    results = [apply_action(root, a) for a in actions]
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.write_text(json.dumps({"digest_built_at": digest.get("built_at"), "at": _now(), "results": results},
                               indent=2, sort_keys=True, default=str) + "\n")
    return results


def _git(repo: Path, *args: str, check: bool = True) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=check).stdout.strip()


def _repair_log(root: Path) -> Path:
    return Path(root) / "agents" / "operations" / "repairs.jsonl"


def repair(campaign_data: dict, root: Path, campaign_dir: Path, repo: Path) -> dict | None:
    """Propose, check and deploy one patch for the most frequent repeating error signature."""
    from .policy import FORBIDDEN_KEYS
    root, repo = Path(root), Path(repo)
    digest_path = root / "ops-digest.json"
    if not digest_path.is_file():
        return None
    errors = [e for e in json.loads(digest_path.read_text()).get("errors", []) if e.get("count", 0) >= MIN_REPEATS]
    if not errors:
        return None
    log_path = _repair_log(root)
    history = [json.loads(line) for line in log_path.read_text().splitlines()] if log_path.is_file() else []
    target = next((e for e in errors
                   if sum(1 for h in history if h.get("signature") == e["signature"]) < MAX_REPAIRS_PER_SIGNATURE), None)
    if target is None:
        return None
    example = Path(target.get("example_log") or "")
    log_tail = example.read_text(errors="replace")[-6000:] if example.is_file() else ""
    referenced = sorted(set(re.findall(r"campaigns/[a-z0-9-]+/(?:stages|config)/[A-Za-z0-9_.\-/]+", log_tail)))
    files = {p: (repo / p).read_text()[:20000] for p in referenced if (repo / p).is_file()}
    from . import llm
    record = {"at": _now(), "signature": target["signature"], "stages": target.get("stages"), "files_shown": list(files)}
    try:
        reply = llm.propose_json(
            campaign_data, "operations",
            "A campaign stage fails repeatedly with the error below. Fix the cause in the campaign's stage scripts or "
            "configs. You may edit only files under campaigns/<name>/stages/ or campaigns/<name>/config/. Never change "
            "a physics setting (cutoffs, k-points, smearing, convergence, pseudopotentials, magnetism, uncertainty "
            "threshold) or a budget. Give exact search/replace edits; each 'old' must occur exactly once in its file. "
            'Return JSON {"edits":[{"path":"...","old":"...","new":"..."}],"check_stage":"<stage id>",'
            '"explanation":"...","pillars":[ids]}.',
            json.dumps({"error": target, "log_tail": log_tail, "files": files}, default=str),
            campaign_dir=campaign_dir)
    except Exception as exc:  # noqa: BLE001
        record.update(outcome="llm_unavailable", error=type(exc).__name__)
        append_jsonl(log_path, record)
        return record
    edits = reply.get("edits") or []
    problems = []
    for e in edits:
        if not REPAIR_PATHS.match(str(e.get("path", ""))) or ".." in str(e.get("path", "")):
            problems.append(f"path not allowed: {e.get('path')}")
        added = str(e.get("new", "")).lower()
        if any(re.search(rf"\b{re.escape(k)}\b\s*[:=]", added) for k in FORBIDDEN_KEYS):
            problems.append(f"edit sets a fixed physics key in {e.get('path')}")
    if not edits or problems:
        record.update(outcome="refused", problems=problems or ["no edits"], explanation=reply.get("explanation"))
        append_jsonl(log_path, record)
        events.emit(root, "supervisor_repair", outcome="refused", signature=target["signature"], problems=problems)
        return record
    scratch = repo.parent / f"{repo.name}-repair"
    branch = os.environ.get("SUPERVISOR_PUSH_BRANCH", "w-alloy-lux-dft-off-spectra-fix")
    subprocess.run(["git", "-C", str(repo), "worktree", "remove", "--force", str(scratch)], capture_output=True)
    _git(repo, "worktree", "add", "-q", "--detach", str(scratch), "HEAD")
    try:
        for e in edits:
            path = scratch / e["path"]
            text = path.read_text()
            if text.count(e["old"]) != 1:
                raise ValueError(f"'old' text is not unique in {e['path']}")
            path.write_text(text.replace(e["old"], e["new"]))
        checks = []
        for e in edits:
            p = scratch / e["path"]
            if p.suffix == ".sh":
                checks.append(["bash", "-n", str(p)])
            elif p.suffix == ".py":
                checks.append([os.environ.get("AI4S_PYTHON", "python3"), "-c",
                               f"compile(open({str(p)!r}).read(), {str(p)!r}, 'exec')"])
        checks.append([os.environ.get("AI4S_PYTHON", "python3"), "-c",
                       "import sys; from pathlib import Path; sys.path.insert(0, 'tools'); "
                       "from ai4s_validate.campaigns import check_campaigns; "
                       "r = check_campaigns(Path('.')); print([str(f) for f in r.errors]); sys.exit(0 if r.ok() else 1)"])
        failed = []
        for cmd in checks:
            r = subprocess.run(cmd, cwd=scratch, capture_output=True, text=True)
            if r.returncode != 0:
                failed.append({"cmd": cmd[:2], "out": (r.stdout + r.stderr)[-800:]})
        if failed:
            record.update(outcome="check_failed", failed=failed, explanation=reply.get("explanation"))
            return record
        _git(scratch, "add", "-A")
        _git(scratch, "commit", "-qm", f"supervisor repair: {target['signature'][:60]}\n\n{reply.get('explanation', '')}")
        sha = _git(scratch, "rev-parse", "HEAD")
        _git(repo, "merge", "-q", "--ff-only", sha)
        push = subprocess.run(["git", "-C", str(repo), "push", "-q", "origin", f"HEAD:{branch}"],
                              capture_output=True, text=True)
        stage = reply.get("check_stage")
        if stage:
            apply_action(root, {"action": "reset_stage", "stage": stage, "reason": f"repair {sha[:8]}"})
        record.update(outcome="deployed", commit=sha, pushed=push.returncode == 0, reset_stage=stage,
                      explanation=reply.get("explanation"), edits=[e["path"] for e in edits])
        return record
    except Exception as exc:  # noqa: BLE001
        record.update(outcome="apply_failed", error=f"{type(exc).__name__}: {exc}")
        return record
    finally:
        subprocess.run(["git", "-C", str(repo), "worktree", "remove", "--force", str(scratch)], capture_output=True)
        append_jsonl(log_path, record)
        events.emit(root, "supervisor_repair", outcome=record.get("outcome"), signature=target["signature"],
                    commit=record.get("commit"))
