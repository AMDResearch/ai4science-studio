"""Per-shard active-learning LLM agents: one agent per (temperature, agent slot) shard of the AL fanout.

After each cycle, a shard's agent reads only its own shard's measurements and decides how to split the next cycle's
DFT label budget over the shard's cell-size tiers, or to stop. Plain code bounds every decision: the 1,024-atom tier
keeps its floor (pillar P11), the total stays inside the shard's cap, and a reply that breaks a bound is replaced by
the deterministic even split and recorded as rejected.

Scale: shards run concurrently in a thread pool (LLM calls are network-bound) capped at `max_concurrent`, and every
decision goes into one SQLite file, not one directory per agent, so 10^4 shards stay cheap on Lustre.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LARGE_TIER = 1024
SCHEMA = """CREATE TABLE IF NOT EXISTS decisions (
  cycle INTEGER NOT NULL, shard TEXT NOT NULL, at TEXT NOT NULL, decision TEXT NOT NULL, source TEXT NOT NULL,
  labels_per_tier TEXT NOT NULL, reason TEXT, pillars TEXT, pillars_sha256 TEXT, observations TEXT,
  PRIMARY KEY (cycle, shard))"""


def even_split(tiers: list[int], budget: int, floor: int) -> dict[int, int]:
    split = {t: budget // len(tiers) for t in tiers}
    if LARGE_TIER in split:
        split[LARGE_TIER] = max(split[LARGE_TIER], floor)
    return split


def validate(reply: dict, tiers: list[int], budget: int, floor: int) -> dict[int, int]:
    """Return the bounded split ({} = stop), or raise ValueError naming the broken bound."""
    if reply.get("decision") == "stop":
        return {}
    raw = reply.get("labels_per_tier")
    if not isinstance(raw, dict):
        raise ValueError("labels_per_tier missing")
    split = {int(k): int(v) for k, v in raw.items()}
    if set(split) != set(tiers):
        raise ValueError(f"labels_per_tier must cover exactly {tiers}")
    if any(v < 0 for v in split.values()):
        raise ValueError("negative label count")
    if sum(split.values()) > budget:
        raise ValueError(f"total {sum(split.values())} exceeds shard budget {budget}")
    if LARGE_TIER in split and split[LARGE_TIER] < floor:
        raise ValueError(f"1,024-atom tier below its floor {floor} (P11)")
    return split


def decide(shard: dict, observations: dict, *, budget: int, floor: int, campaign_data: dict | None,
           campaign_dir: Path, use_llm: bool) -> dict:
    """One shard agent's decision for one cycle. Pure apart from the LLM call; never raises on a bad reply."""
    tiers = [int(t["tier_sites"]) for t in shard["tiers"]]
    split, source, reason, pillars, digest = even_split(tiers, budget, floor), "even split", "LLM disabled", [], None
    if use_llm and campaign_data is not None:
        from . import llm
        payload = {"shard": shard["shard_id"], "temperature_K": shard["temperature_K"],
                   "composition_hypothesis": shard.get("composition_hypothesis"), "tiers": tiers,
                   "label_budget": budget, "large_tier_floor": floor, "observations": observations}
        try:
            reply = llm.propose_json(
                campaign_data, "active_learning",
                "You are the active-learning agent of ONE shard. From its own measurements only, return JSON "
                '{"decision": "continue"|"stop", "labels_per_tier": {"<tier>": int}, "reason": str, "pillars": []}. '
                "Spend labels where the model is most uncertain, keep every tier covered, never drop the 1,024-atom "
                "tier below its floor, and stay inside the label budget. Do not change physics settings.",
                json.dumps(payload, sort_keys=True, default=str), campaign_dir=campaign_dir)
            split = validate(reply, tiers, budget, floor)
            source, reason = "llm", str(reply.get("reason", ""))[:500]
            pillars, digest = reply.get("pillars", []), reply.get("_pillars_sha256")
        except Exception as exc:  # noqa: BLE001 - a bad reply falls back, and the rejection is recorded
            reason = f"LLM reply rejected: {type(exc).__name__}: {exc}"[:500]
    return {"shard": shard["shard_id"], "decision": "stop" if source == "llm" and not split else "continue",
            "source": source, "labels_per_tier": {str(k): v for k, v in split.items()}, "reason": reason,
            "pillars": pillars, "pillars_sha256": digest, "observations": observations}


class Store:
    """All shard decisions of a campaign in OUTPUT_DIR/agents/al-shards.sqlite (single writer: the driver)."""

    def __init__(self, output_dir: Path):
        self.path = Path(output_dir) / "agents" / "al-shards.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute(SCHEMA)

    def _db(self):
        return sqlite3.connect(self.path, timeout=60)

    def done(self, cycle: int) -> set[str]:
        with self._db() as db:
            return {r[0] for r in db.execute("SELECT shard FROM decisions WHERE cycle = ?", (cycle,))}

    def put(self, cycle: int, row: dict) -> None:
        at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (cycle, row["shard"], at, row["decision"], row["source"], json.dumps(row["labels_per_tier"]),
                        row["reason"], json.dumps(row["pillars"]), row["pillars_sha256"],
                        json.dumps(row["observations"], default=str)))

    def summary(self, cycle: int) -> dict:
        with self._db() as db:
            rows = db.execute("SELECT source, decision, COUNT(*) FROM decisions WHERE cycle = ? GROUP BY 1, 2",
                              (cycle,)).fetchall()
        return {f"{s}/{d}": n for s, d, n in rows}


def run_cycle(plan: dict, observations: dict[str, dict], *, cycle: int, output_dir: Path, campaign_dir: Path,
              campaign_data: dict | None, budget: int, floor: int, max_concurrent: int, use_llm: bool) -> dict:
    """Run every shard agent that has no decision for this cycle yet; safe to re-run after a crash."""
    store = Store(output_dir)
    todo = [s for s in plan["shards"] if s["shard_id"] not in store.done(cycle)]
    with ThreadPoolExecutor(max_workers=max(1, max_concurrent)) as pool:
        futures = [pool.submit(decide, s, observations.get(s["shard_id"], {}), budget=budget, floor=floor,
                               campaign_data=campaign_data, campaign_dir=campaign_dir, use_llm=use_llm)
                   for s in todo]
        for future in futures:
            store.put(cycle, future.result())
    return {"cycle": cycle, "shards": len(plan["shards"]), "ran_now": len(todo), "decisions": store.summary(cycle),
            "store": str(store.path)}
