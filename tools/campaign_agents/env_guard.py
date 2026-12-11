"""Python environment guard of a campaign run: a pip-freeze baseline, drift detection and explicit upgrades.

The shared venv cannot be rebuilt (local HPC builds), so every driver start compares its pip freeze with
RUN_ROOT/pip-freeze.baseline.txt. Upgrading is explicit and recorded; old baselines are kept.
  record   (driver start)  append a run-manifest row; exit 3 when the freeze differs from the baseline
  accept   (a person)      make the current freeze the baseline (the old one becomes pip-freeze.baseline.<UTC>.txt)
  status                   baseline vs current environment, and the upgrade history
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import hashlib
import json
import subprocess
import sys
from pathlib import Path

BASELINE = "pip-freeze.baseline.txt"
LEGACY_BASELINE = "pip-freeze.first.txt"
MANIFEST = "run-manifest.jsonl"


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _git(path, *args) -> str:
    return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True).stdout.strip()


def freeze(python: str) -> str:
    out = subprocess.run([python, "-m", "pip", "freeze"], capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"{python} -m pip freeze failed: {out.stderr.strip()[-300:]}")
    return out.stdout


def baseline(root: Path) -> Path:
    root = Path(root)
    base, legacy = root / BASELINE, root / LEGACY_BASELINE
    if not base.exists() and legacy.exists():
        legacy.rename(base)
    return base


def _append(root: Path, row: dict) -> None:
    with open(Path(root) / MANIFEST, "a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def _clear_drift_stop(root: Path) -> bool:
    stop = Path(root) / "STOP"
    if stop.is_file() and stop.read_text().startswith("env drift"):
        stop.unlink()
        return True
    return False


def record(root, repo, engine, run_id: str, python: str) -> int:
    root = Path(root)
    current = freeze(python)
    base = baseline(root)
    if not base.exists():
        base.write_text(current)
    reference = base.read_text()
    drift = _sha(reference) != _sha(current)
    approvals = root / "agents" / "approvals"
    row = {"at": _now().isoformat(timespec="seconds"), "kind": "start", "run_id": run_id,
           "studio_commit": _git(repo, "rev-parse", "HEAD"),
           "studio_dirty": bool(_git(repo, "status", "--porcelain", "--untracked-files=no")),
           "engine_commit": _git(engine, "rev-parse", "HEAD"), "python": python,
           "pip_freeze_sha256": _sha(current), "baseline_sha256": _sha(reference),
           "approvals_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(approvals.glob("*.yaml"))}}
    (root / "pip-freeze.txt").write_text(current)
    if drift:
        (root / "logs").mkdir(parents=True, exist_ok=True)
        diff = difflib.unified_diff(reference.splitlines(), current.splitlines(), "baseline", "this start", lineterm="")
        (root / "logs" / "env-drift.diff").write_text("\n".join(diff) + "\n")
        row["env_drift"] = True
    _append(root, row)
    from .events import emit
    emit(root, "env_check", drift=drift, pip_freeze_sha256=row["pip_freeze_sha256"][:16], run_id=run_id)
    return 3 if drift else 0


def accept(root, python: str, note: str, by: str) -> dict:
    """Upgrade: the current environment becomes the baseline; the previous baseline and its drift diff are kept."""
    root = Path(root)
    current = freeze(python)
    base = baseline(root)
    old = base.read_text() if base.exists() else None
    if old is not None and _sha(old) == _sha(current):
        return {"changed": False, "baseline_sha256": _sha(current), "stop_removed": _clear_drift_stop(root)}
    stamp = _now().strftime("%Y%m%dT%H%M%SZ")
    archived = None
    if old is not None:
        archived = root / f"pip-freeze.baseline.{stamp}.txt"
        base.rename(archived)
    drift_log = root / "logs" / "env-drift.diff"
    if drift_log.exists():
        drift_log.rename(drift_log.with_name(f"env-drift.{stamp}.diff"))
    (root / BASELINE).write_text(current)
    row = {"at": _now().isoformat(timespec="seconds"), "kind": "env_upgrade", "by": by, "note": note,
           "from_sha256": _sha(old) if old is not None else None, "to_sha256": _sha(current),
           "previous_baseline": archived.name if archived else None}
    _append(root, row)
    row["stop_removed"] = _clear_drift_stop(root)
    return row


def status(root, python: str) -> dict:
    root = Path(root)
    base = baseline(root)
    current = freeze(python)
    rows = [json.loads(x) for x in ((root / MANIFEST).read_text().splitlines() if (root / MANIFEST).is_file() else [])
            if x.strip()]
    reference = base.read_text() if base.exists() else None
    return {"baseline_sha256": _sha(reference) if reference is not None else None, "current_sha256": _sha(current),
            "matches": reference is not None and _sha(reference) == _sha(current),
            "upgrades": [r for r in rows if r.get("kind") == "env_upgrade"],
            "previous_baselines": sorted(p.name for p in root.glob("pip-freeze.baseline.*.txt"))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["record", "accept", "status"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--repo")
    ap.add_argument("--engine")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--note")
    ap.add_argument("--by", default="")
    a = ap.parse_args(argv)
    if a.action == "record":
        if not (a.repo and a.engine):
            ap.error("record needs --repo and --engine")
        return record(a.root, a.repo, a.engine, a.run_id, a.python)
    if a.action == "accept":
        if not a.note:
            ap.error("accept needs --note (why the environment changed)")
        print(json.dumps(accept(a.root, a.python, a.note, a.by), indent=2, sort_keys=True))
        return 0
    print(json.dumps(status(a.root, a.python), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
