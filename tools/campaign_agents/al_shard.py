"""Per-shard active-learning LLM agents: one agent per (temperature, agent slot) shard of the AL fanout.

After each cycle, a shard's agent reads only its own shard's measurements and decides how to split the next cycle's
DFT label budget over the shard's cell-size tiers, or to stop. Plain code bounds every decision: labels never grow
with cell size (the pyramid), the 1,024-atom tier keeps its floor (pillar P11), the total stays inside the shard's
cap, and a reply that breaks a bound is replaced by the campaign's planned pyramid and recorded as rejected.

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


def planned_split(shard: dict) -> dict[int, int]:
    """The campaign's pyramid: each tier's planned label cap (many small cells, fewer large ones)."""
    return {int(t["tier_sites"]): int(t["max_dft_labels"]) for t in shard["tiers"]}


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
    ordered = sorted(split)
    if any(split[a] < split[b] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("labels must not grow with cell size (pyramid)")
    return split


def decide(shard: dict, observations: dict, *, budget: int, floor: int, campaign_data: dict | None,
           campaign_dir: Path, use_llm: bool) -> dict:
    """One shard agent's decision for one cycle. Pure apart from the LLM call; never raises on a bad reply."""
    tiers = [int(t["tier_sites"]) for t in shard["tiers"]]
    split, source, reason, pillars, digest = planned_split(shard), "planned pyramid", "LLM disabled", [], None
    if use_llm and campaign_data is not None:
        from . import llm
        payload = {"shard": shard["shard_id"], "temperature_K": shard["temperature_K"],
                   "composition_hypothesis": shard.get("composition_hypothesis"), "tiers": tiers,
                   "label_budget": budget, "large_tier_floor": floor, "planned_pyramid": planned_split(shard),
                   "observations": observations}
        try:
            reply = llm.propose_json(
                campaign_data, "al_shard",
                "You are the active-learning agent of ONE shard. From its own measurements only, return JSON "
                '{"decision": "continue"|"stop", "labels_per_tier": {"<tier>": int}, "reason": str, "pillars": []}. '
                "Keep the pyramid: never give a larger cell more labels than a smaller one, and never drop the "
                "1,024-atom tier below its floor. Spend labels where the model is most uncertain and stay inside the "
                "label budget. Do not change physics settings.",
                json.dumps(payload, sort_keys=True, default=str), campaign_dir=campaign_dir, key=shard["shard_id"])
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


def collect(plan: dict, fanout: Path) -> dict[str, dict]:
    """Per-shard measurements from each tier run's latest engine iteration_*/state.json; writes observations.json."""
    obs: dict[str, dict] = {}
    for shard in plan["shards"]:
        tiers = {}
        for tier in shard["tiers"]:
            states = sorted((fanout / tier["run_dir"]).glob("iteration_*/state.json"))
            if not states:
                tiers[str(tier["tier_sites"])] = {"status": "not run"}
                continue
            s = json.loads(states[-1].read_text())
            tiers[str(tier["tier_sites"])] = {k: s.get(k) for k in (
                "iteration", "status", "n_candidates", "n_selected", "n_dft_converged", "n_dft_failed",
                "score_min", "score_max", "score_mean", "accuracy_triggered", "n_training_frames_total")}
            probe = fanout / tier["run_dir"] / "qe-local-curvature.json"
            if probe.is_file():
                tiers[str(tier["tier_sites"])]["qe_local_curvature"] = json.loads(probe.read_text())
        obs[shard["shard_id"]] = {"tiers": tiers}
    (fanout / "observations.json").write_text(json.dumps(obs, indent=1, sort_keys=True) + "\n")
    return obs


def apply(plan: dict, fanout: Path, output_dir: Path, cycle: int) -> dict:
    """Write each shard agent's per-tier label cap into its tier al-run.yaml; a stopped shard gets a .stop marker."""
    import yaml
    rows = {}
    with Store(output_dir)._db() as db:
        for shard, decision, labels in db.execute(
                "SELECT shard, decision, labels_per_tier FROM decisions WHERE cycle = ?", (cycle,)):
            rows[shard] = (decision, json.loads(labels))
    applied = stopped = 0
    for shard in plan["shards"]:
        if shard["shard_id"] not in rows:
            continue
        decision, labels = rows[shard["shard_id"]]
        apply_one(shard, decision, labels, fanout, cycle, yaml)
        applied += decision != "stop"
        stopped += decision == "stop"
    return {"cycle": cycle, "applied": applied, "stopped": stopped}


def apply_one(shard: dict, decision: str, labels: dict, fanout: Path, cycle: int, yaml) -> None:
    for tier in shard["tiers"]:
        path = fanout / tier["config_file"]
        stop = path.with_name(".stop")
        if decision == "stop":
            stop.parent.mkdir(parents=True, exist_ok=True)
            stop.write_text(f"cycle {cycle}\n")
            continue
        stop.unlink(missing_ok=True)
        cap = int(labels[str(tier["tier_sites"])])
        path.parent.mkdir(parents=True, exist_ok=True)
        # Pilots write al-run.yaml when they prepare the tier; the cap file is read there.
        path.with_name("cap.json").write_text(json.dumps({"cycle": cycle, "max_dft": cap}) + "\n")
        if path.is_file():
            cfg = yaml.safe_load(path.read_text())
            cfg["loop"]["max_dft_calculations"] = cap
            cfg["vars"]["AL_MAX_DFT"] = str(cap)
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def run_cycle(plan: dict, observations: dict[str, dict], *, cycle: int, output_dir: Path, campaign_dir: Path,
              campaign_data: dict | None, budget: int, floor: int, max_concurrent: int, use_llm: bool,
              fanout: Path | None = None) -> dict:
    """Run every shard agent that has no decision for this cycle yet; safe to re-run after a crash.

    Cycle 1 has no measurements, so its agents take the planned pyramid without an LLM call. With ``fanout``
    each decision is written to its shard's cap.json as it arrives, so running pilots pick it up."""
    import yaml
    store = Store(output_dir)
    todo = [s for s in plan["shards"] if s["shard_id"] not in store.done(cycle)]
    use_llm = use_llm and cycle > 1
    by_id = {s["shard_id"]: s for s in todo}
    with ThreadPoolExecutor(max_workers=max(1, max_concurrent)) as pool:
        futures = [pool.submit(decide, s, observations.get(s["shard_id"], {}), budget=budget, floor=floor,
                               campaign_data=campaign_data, campaign_dir=campaign_dir, use_llm=use_llm)
                   for s in todo]
        from . import lessons
        for future in futures:
            row = future.result()
            if not use_llm:
                row["reason"] = "cycle 1: no measurements yet, planned pyramid"
            store.put(cycle, row)
            if fanout is not None:
                apply_one(by_id[row["shard"]], row["decision"], row["labels_per_tier"], fanout, cycle, yaml)
            lessons.record(output_dir, "al_shard", "split", outcome=row["decision"], shard=row["shard"],
                           al_cycle=cycle, source=row["source"], labels_per_tier=row["labels_per_tier"],
                           observations={k: v for k, v in (row.get("observations") or {}).items()
                                         if isinstance(v, (int, float, bool))})
    return {"cycle": cycle, "shards": len(plan["shards"]), "ran_now": len(todo), "decisions": store.summary(cycle),
            "store": str(store.path)}
