"""Coordinator state: OUTPUT_DIR/agents/state.json and one stage-results/<id>.json per stage run."""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path


class State:
    def __init__(self, output_dir: Path):
        self.root = Path(output_dir) / "agents"
        self.path = self.root / "state.json"
        self.results = self.root / "stage-results"
        self.data = json.loads(self.path.read_text()) if self.path.is_file() else {"stages": {}}

    def stage(self, sid: str) -> dict:
        return self.data["stages"].get(sid, {"state": "pending"})

    def record(self, sid: str, **fields) -> dict:
        entry = {**self.stage(sid), **fields, "updated": _now()}
        self.data["stages"][sid] = entry
        self.results.mkdir(parents=True, exist_ok=True)
        _atomic_write(self.results / f"{sid}.json", json.dumps({"stage": sid, **entry}, indent=2, sort_keys=True))
        return entry

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        _atomic_write(self.path, json.dumps(self.data, indent=2, sort_keys=True))


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text + "\n")
    os.replace(tmp, path)
