"""Coordinator state: OUTPUT_DIR/agents/state.json and one stage-results/<id>.json per stage run.

Crash safety: every write is atomic (temp file + rename) and state.json is saved after each stage, so a coordinator
killed mid-tick loses at most the stage it was running. On load, a stage-results file newer than state.json (written
just before a kill) is merged back. A lock file keeps two coordinators from running on the same OUTPUT_DIR; a lock
left by a dead process (same host, pid gone) is taken over.
"""
from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import socket
from pathlib import Path


class LockError(RuntimeError):
    pass


class AgentSlots:
    """Bound concurrent processes for one agent task using kernel-released advisory locks."""

    def __init__(self, output_dir: Path, task: str, limit: int):
        if limit < 1:
            raise ValueError("agent concurrency limit must be at least 1")
        self.root = Path(output_dir) / "agents" / "slots" / task
        self.limit = limit
        self.fd = None

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        for index in range(self.limit):
            fd = os.open(self.root / f"{index}.lock", os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            self.fd = fd
            os.ftruncate(fd, 0)
            os.write(fd, json.dumps({"pid": os.getpid(), "host": socket.gethostname()}).encode())
            return self
        raise LockError(f"{self.limit} concurrent {self.root.name} processes already active")

    def __exit__(self, *exc):
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)


class State:
    def __init__(self, output_dir: Path):
        self.root = Path(output_dir) / "agents"
        self.path = self.root / "state.json"
        self.results = self.root / "stage-results"
        self.data = json.loads(self.path.read_text()) if self.path.is_file() else {"stages": {}}
        self._recover()

    def _recover(self) -> None:
        """Merge stage results written after the last state.json save (a kill between the two writes)."""
        if not self.results.is_dir():
            return
        for f in self.results.glob("*.json"):
            try:
                entry = json.loads(f.read_text())
            except ValueError:
                continue
            sid = entry.pop("stage", f.stem)
            if entry.get("updated", "") > self.data["stages"].get(sid, {}).get("updated", ""):
                self.data["stages"][sid] = entry

    def stage(self, sid: str) -> dict:
        return self.data["stages"].get(sid, {"state": "pending"})

    def record(self, sid: str, **fields) -> dict:
        before = self.stage(sid).get("state")
        entry = {**self.stage(sid), **fields, "updated": _now()}
        if entry.get("state") != before:
            from .events import emit
            emit(self.root.parent, "stage_state", stage=sid, state=entry.get("state"), previous=before,
                 note=str(entry.get("note") or "")[:300] or None, exit_code=entry.get("exit_code"),
                 mode=entry.get("mode"), log=entry.get("log"))
        self.data["stages"][sid] = entry
        self.results.mkdir(parents=True, exist_ok=True)
        _atomic_write(self.results / f"{sid}.json", json.dumps({"stage": sid, **entry}, indent=2, sort_keys=True))
        self.save()
        return entry

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        _atomic_write(self.path, json.dumps(self.data, indent=2, sort_keys=True))


class Lock:
    """Exclusive coordinator lock on OUTPUT_DIR/agents/coordinator.lock (O_EXCL create)."""

    def __init__(self, output_dir: Path):
        self.path = Path(output_dir) / "agents" / "coordinator.lock"

    def __enter__(self) -> Lock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        me = {"host": socket.gethostname(), "pid": os.getpid(), "since": _now()}
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                holder = self._holder()
                if holder and (self._dead(holder) or self._expired(holder)):
                    self.path.unlink(missing_ok=True)  # crashed coordinator, or one older than any tick
                    continue
                raise LockError(f"another coordinator holds {self.path}: {holder}") from None
            with os.fdopen(fd, "w") as fh:
                json.dump(me, fh)
            return self
        raise LockError(f"could not take {self.path}")

    def __exit__(self, *exc) -> None:
        self.path.unlink(missing_ok=True)

    def _holder(self) -> dict | None:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return None

    @staticmethod
    def _expired(holder: dict) -> bool:
        """A tick takes minutes; a lock older than LOCK_MAX_AGE_S (any host) was left by a killed coordinator."""
        try:
            since = dt.datetime.fromisoformat(holder["since"])
        except (KeyError, TypeError, ValueError):
            return False
        return (dt.datetime.now(dt.timezone.utc) - since).total_seconds() > float(
            os.environ.get("LOCK_MAX_AGE_S", "3600"))

    @staticmethod
    def _dead(holder: dict) -> bool:
        if holder.get("host") != socket.gethostname():
            return False  # cannot check a process on another host: a person removes the lock
        try:
            os.kill(int(holder["pid"]), 0)
        except ProcessLookupError:
            return True
        except (PermissionError, KeyError, ValueError):
            return False
        return False


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds")


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as fh:
        fh.write(text + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
