"""Ramp probe: measure the hosted-LLM limits before the full fanout, with no compute.

step 1 (sweep): about 500 real shard-agent decisions at increasing concurrency per model; records latency, errors
                and throughput, and recommends execution_policy.admission.max_llm_calls (highest level that stayed clean).
step 2 (branch): every shard agent of one branch (the full fanout size) at the recommended concurrency.
Decisions are real shard-agent calls on synthetic observations; they go to a probe store, never a branch.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _plan(campaign_data: dict) -> dict:
    import sys

    import yaml
    stages = Path(campaign_data["_campaign_dir"]) / "stages"
    sys.path.insert(0, str(stages))
    import active_learning_fanout as fanout
    alloy = yaml.safe_load((stages.parent / "config" / "alloy-sro-six-element-lux.yaml").read_text())
    return fanout.build_plan(campaign_data, alloy)


def _one(shard: dict, campaign_data: dict, budget: int, floor: int, model: str | None) -> dict:
    from . import al_shard, llm
    data = campaign_data
    if model:
        data = {**campaign_data, "llm": {**campaign_data["llm"], "roles": {**campaign_data["llm"]["roles"],
                                                                        "al_shard": model}}}
    started = time.monotonic()
    row = al_shard.decide(shard, {}, budget=budget, floor=floor, campaign_data=data,
                          campaign_dir=Path(campaign_data["_campaign_dir"]), use_llm=True)
    return {"shard": shard["shard_id"], "model": model or llm.binding_name(campaign_data, "al_shard", shard["shard_id"]),
            "seconds": round(time.monotonic() - started, 2), "source": row["source"],
            "error": row["reason"] if row["source"] != "llm" else None}


def _level(shards, campaign_data, budget, floor, model, conc) -> dict:
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        rows = list(pool.map(lambda s: _one(s, campaign_data, budget, floor, model), shards))
    wall = time.monotonic() - t0
    secs = sorted(r["seconds"] for r in rows)
    ok = [r for r in rows if r["source"] == "llm"]
    return {"model": model, "concurrency": conc, "agents": len(rows), "ok": len(ok),
            "error_rate": round(1 - len(ok) / len(rows), 4) if rows else None,
            "median_s": secs[len(secs) // 2] if secs else None, "p90_s": secs[int(0.9 * (len(secs) - 1))] if secs else None,
            "wall_s": round(wall, 1), "agents_per_min": round(60 * len(rows) / wall, 1) if wall else None,
            "errors": sorted({r["error"][:120] for r in rows if r["error"]})[:5]}


def run(campaign_data: dict, out: Path, *, step: str, levels=(24, 48, 96), per_level: int = 80,
        max_error_rate: float = 0.02, models: list[str] | None = None) -> dict:
    """Run one ramp step; writes OUT/ramp/<step>.json and returns it."""
    import os
    os.environ.setdefault("CAMPAIGN_ROOT", str(out))
    plan = _plan(campaign_data)
    al = campaign_data["active_learning"]
    budget = sum(int(v) for v in al["dft_labels_per_tier"].values())
    floor = int(al["large_tier_label_floor"])
    roles = campaign_data["llm"]["roles"]["al_shard"]
    models = models or (roles if isinstance(roles, list) else [roles])
    shards = plan["shards"]
    result: dict = {"step": step, "models": models, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if step == "sweep":
        rows, cursor = [], 0
        for model in models:
            for conc in levels:
                batch = shards[cursor:cursor + per_level]
                cursor += per_level
                rows.append(_level(batch, campaign_data, budget, floor, model, conc))
        # A model's safe level is the highest one below its first failing level, never above it.
        per_model = {}
        for m in models:
            safe = 0
            for r in sorted((r for r in rows if r["model"] == m), key=lambda r: r["concurrency"]):
                if r["error_rate"] is None or r["error_rate"] > max_error_rate:
                    break
                safe = r["concurrency"]
            per_model[m] = safe
        result.update(levels=rows, recommended_max_llm_calls=sum(per_model.values()), per_model_clean=per_model,
                      agents=sum(r["agents"] for r in rows))
    elif step == "branch":
        conc = int((campaign_data.get("execution_policy") or {}).get("admission", {}).get("max_llm_calls") or 24)
        result["levels"] = [_level(shards, campaign_data, budget, floor, None, conc)]
        result["agents"] = len(shards)
    else:
        raise ValueError(f"unknown ramp step {step!r} (sweep, branch)")
    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = Path(out) / "ramp" / f"{step}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result
