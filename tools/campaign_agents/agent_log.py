"""Per-agent, per-cycle decision logs: OUTPUT_DIR/agents/logs/<agent>/cycle-<NNN>[-<label>]/{log.jsonl,log.txt}.

Every entry records (1) what the agent monitors, (2) what it observed that matters for the decision, and
(3) the decision and why. log.jsonl is for tools; log.txt is the same content for people. Entries are appended.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

RE_CYCLE = re.compile(r"^cycle-(\d+)")


class AgentLog:
    def __init__(self, output_dir: Path, agent: str, monitors: list[str]):
        self.agent = agent
        self.monitors = list(monitors)
        self.root = Path(output_dir) / "agents" / "logs" / agent

    def cycles(self) -> list[int]:
        if not self.root.is_dir():
            return []
        return sorted({int(m.group(1)) for p in self.root.iterdir() if p.is_dir() and (m := RE_CYCLE.match(p.name))})

    def next_cycle(self) -> int:
        return 1 + max(self.cycles(), default=0)

    def cycle_dir(self, cycle: int, label: str | None = None) -> Path:
        return self.root / (f"cycle-{cycle:03d}" + (f"-{label}" if label else ""))

    def write(self, cycle: int, *, observations: dict, decision: str, reason: str, label: str | None = None,
              subject: str | None = None) -> Path:
        d = self.cycle_dir(cycle, label)
        d.mkdir(parents=True, exist_ok=True)
        entry = {"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "agent": self.agent,
                 "cycle": cycle, "subject": subject, "monitors": self.monitors, "observations": observations,
                 "decision": decision, "reason": reason}
        with (d / "log.jsonl").open("a") as fh:
            fh.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        obs = "\n".join(f"    {k}: {json.dumps(v, sort_keys=True, default=str)}" for k, v in observations.items())
        text = (f"[{entry['at']}] {self.agent} cycle {cycle}" + (f" - {subject}" if subject else "") + "\n"
                + "  monitors:\n" + "".join(f"    - {m}\n" for m in self.monitors)
                + "  observed:\n" + (obs + "\n" if obs else "    (nothing)\n")
                + f"  decision: {decision}\n  why: {reason}\n\n")
        with (d / "log.txt").open("a") as fh:
            fh.write(text)
        return d

    def entries(self, cycle: int, label: str | None = None) -> list[dict]:
        p = self.cycle_dir(cycle, label) / "log.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []
