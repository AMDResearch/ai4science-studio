"""Append-only JSON-lines files that survive a kill mid-write."""
from __future__ import annotations

import json
import os
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSON-lines file. A torn last line (the process was killed while appending) is ignored and reported;
    a bad line anywhere else is corruption and raises."""
    path = Path(path)
    if not path.is_file():
        return []
    lines = [x for x in path.read_text().splitlines() if x.strip()]
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except ValueError:
            if i == len(lines) - 1:
                print(f"NOTE: {path}: ignoring a truncated last line (interrupted write)")
                break
            raise ValueError(f"{path}: line {i + 1} is not valid JSON (file corrupted, not just truncated)") from None
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    """Append one row and flush it to disk. A torn last line from an earlier kill is cut off first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size:
        with path.open("rb+") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                data = path.read_bytes()
                fh.seek(0)
                fh.truncate(data.rfind(b"\n") + 1)
    with path.open("a") as fh:
        fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
