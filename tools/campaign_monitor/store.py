"""Append-only event log: one events.jsonl per campaign under the root, mirrored in memory."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Callable

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")
REQUIRED = ("ts", "source", "kind", "data")


def problem(ev: Any) -> str | None:
    """Why an event is refused, or None. The full shape is schemas/campaign-event.schema.json."""
    if not isinstance(ev, dict):
        return "event is not an object"
    missing = [k for k in REQUIRED if k not in ev]
    if missing:
        return f"missing {', '.join(missing)}"
    if not isinstance(ev["ts"], (int, float)) or isinstance(ev["ts"], bool):
        return "ts is not a number"
    if not isinstance(ev["kind"], str) or not isinstance(ev["source"], str) or not isinstance(ev["data"], dict):
        return "kind and source must be strings and data an object"
    if not NAME.match(str(ev.get("campaign") or "default")):
        return "campaign name is not a plain file name"
    return None


class Store:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.listeners: list[Callable[[dict], None]] = []
        self.events: dict[str, list[dict]] = {}
        for path in sorted(self.root.glob("*/events.jsonl")):
            rows = []
            for line in path.read_text().splitlines():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
            self.events[path.parent.name] = rows

    def append(self, batch: list[Any]) -> tuple[int, list[str]]:
        """Store the valid events of a batch; returns (stored, reasons for the refused ones)."""
        refused, touched = [], {}
        with self.lock:
            for ev in batch:
                why = problem(ev)
                if why:
                    refused.append(why)
                    continue
                name = ev.get("campaign") or "default"
                rows = self.events.setdefault(name, [])
                ev = dict(ev, campaign=name, seq=len(rows) + 1)
                rows.append(ev)
                touched.setdefault(name, []).append(ev)
            for name, rows in touched.items():
                (self.root / name).mkdir(exist_ok=True)
                with open(self.root / name / "events.jsonl", "a") as fh:
                    fh.writelines(json.dumps(e, separators=(",", ":")) + "\n" for e in rows)
        for rows in touched.values():
            for ev in rows:
                for listen in self.listeners:
                    listen(ev)
        return sum(len(r) for r in touched.values()), refused

    def after(self, campaign: str, seq: int, limit: int = 5000) -> list[dict]:
        return self.events.get(campaign, [])[max(0, seq) : max(0, seq) + limit]

    def campaigns(self) -> list[dict]:
        out = [{"name": n, "events": len(r), "first_ts": r[0]["ts"], "last_ts": r[-1]["ts"]} for n, r in self.events.items() if r]
        return sorted(out, key=lambda c: -c["last_ts"])
