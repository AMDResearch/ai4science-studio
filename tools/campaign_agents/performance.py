"""Measured performance across campaign branches: wall time, CPU, memory, GPU compute and memory, LLM agents."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

_SAMPLE = re.compile(r"^(?:(\d+):\s*)?GPU\[(\d+)\]\s*:\s*(.+?):\s*([\d.]+)\s*$")
_METRIC = {"GPU use (%)": "use_percent", "GPU Memory Allocated (VRAM%)": "vram_percent",
           "GPU Memory Read/Write Activity (%)": "memory_activity_percent"}


def _stats(values):
    return {"mean": round(mean(values), 2), "max": max(values)} if values else None


def _gpu_samples(path: Path) -> dict:
    """GPU compute use, VRAM allocated and memory activity per GPU from a rocm-smi sample log."""
    per = defaultdict(lambda: defaultdict(list))
    n = 0
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("sample="):
            n += 1
            continue
        m = _SAMPLE.match(line.strip())
        if m and m.group(3) in _METRIC:
            per[(m.group(1) or "0", int(m.group(2)))][_METRIC[m.group(3)]].append(float(m.group(4)))
    if not per:
        return {"status": "unavailable", "source": str(path), "samples": n}
    allv = defaultdict(list)
    gpus = {}
    for (node, gpu), metrics in sorted(per.items()):
        gpus[f"{node}:{gpu}"] = {k: _stats(v) for k, v in metrics.items()}
        for k, v in metrics.items():
            allv[k].extend(v)
    out = {"status": "measured", "source": str(path), "samples": n, "gpus_seen": len(gpus),
           **{k: _stats(v) for k, v in allv.items()}, "per_gpu": gpus}
    # kept for older readers
    out["mean_gpu_use_percent"] = (out.get("use_percent") or {}).get("mean")
    out["max_gpu_use_percent"] = (out.get("use_percent") or {}).get("max")
    return out


def _timed_process(path: Path) -> dict | None:
    fields = path.read_text().split(maxsplit=3)
    if len(fields) != 4:
        return None
    start, end, code, log = fields
    return {"source": str(path), "log": log, "started_epoch": int(start),
            "finished_epoch": int(end), "wall_seconds": max(0, int(end) - int(start)),
            "exit_code": int(code)}


def collect(root: Path) -> dict:
    """Return available records; missing measurements are never inferred from allocations."""
    root = Path(root)
    branches = sorted((root / "hypotheses").glob("cycle-*/H*/run"))
    if not branches:
        branches = [root]
    rows = []
    for branch in branches:
        match = re.search(r"cycle-(\d+)/(H\d+)/run$", branch.as_posix())
        identity = {"cycle": int(match.group(1)), "hypothesis": match.group(2)} if match else {
            "cycle": None, "hypothesis": None}
        for path in sorted((branch / "agents/stage-logs").glob("*.timing.json")):
            rows.append({**identity, "kind": "stage_launch", "source": str(path),
                         **json.loads(path.read_text()), "gpu": {"status": "unavailable"}})
        for path in sorted((branch / "agents/performance/slurm").glob("*/*.json")):
            rows.append({**identity, "kind": "slurm_job", "source": str(path), **json.loads(path.read_text()),
                         "gpu": {"status": "unavailable"}})
        for path in sorted((branch / "radiation/demo-sector/seeds").glob("seed-*.timing")):
            timing = _timed_process(path)
            if timing is not None:
                summary = path.with_name(path.stem) / "transport-summary.json"
                damage = json.loads(summary.read_text()) if summary.is_file() else {}
                rows.append({**identity, "kind": "openmc_seed", "stage": "demo_sector_transport",
                             "seed": path.stem.removeprefix("seed-"), **timing,
                             "armour_nrt_dpa_per_s": damage.get("armour_nrt_dpa_per_s"),
                             "armour_nrt_dpa_per_fpy": damage.get("armour_nrt_dpa_per_fpy"),
                             "gpu": {"status": "not_applicable"}})
        path = branch / "logs/spectra-pka-run.timing"
        if path.is_file():
            timing = _timed_process(path)
            if timing is not None:
                rows.append({**identity, "kind": "spectra_pka_run", "stage": "pka_spectra", **timing,
                             "gpu": {"status": "not_applicable"}})
        for path in sorted((branch / "kmc").glob("*.timing")):
            timing = _timed_process(path)
            if timing is not None:
                rows.append({**identity, "kind": "kmc_process", "stage": "kmc", "step": path.stem,
                             **timing, "gpu": {"status": "not_applicable"}})
        for stage, directory in (("finetune", "finetune"), ("finetune_ensemble", "finetune-ensemble")):
            for path in sorted((branch / directory / "models" / "performance").glob("*.timing")):
                timing = _timed_process(path)
                if timing is not None:
                    trace = path.with_suffix(".log")
                    rows.append({**identity, "kind": "finetune_job", "stage": stage, **timing,
                                 "gpu": _gpu_samples(trace) if trace.is_file() else {"status": "unavailable"},
                                 "gpu_scope": "allocation; not attributable to individual variants"})
        fanout = branch / "active-learning-fanout" / "temperatures"
        for tier in sorted(fanout.glob("T*/agents/A*/tier-*")):
            shard = {"temperature": tier.parent.parent.parent.name, "agent": tier.parent.name,
                     "tier": int(tier.name.split("-")[1])}
            for path in sorted((tier / "logs").glob("*.timing")):
                timing = _timed_process(path)
                if timing is not None:
                    rows.append({**identity, **shard, "kind": "shard_worker", **timing})
            for path in sorted((tier / "run").glob("iteration_*/state.json")):
                state = json.loads(path.read_text())
                rows.append({**identity, **shard, "kind": "al_iteration", "iteration": state.get("iteration"),
                             "source": str(path), "timings_sec": state.get("timings_sec", {}),
                             "status": state.get("status")})
            for path in sorted((tier / "run/qe-gpu-telemetry").glob("*.log")):
                rows.append({**identity, **shard, "kind": "qe_gpu_process", "gpu": _gpu_samples(path)})
        for path in sorted((branch / "agents/performance/gpu").glob("*/*.timing")):
            timing = _timed_process(path)
            if timing is not None:
                trace = path.with_suffix(".log")
                rows.append({**identity, "kind": "gpu_job", "stage": path.parent.name, **timing,
                             "gpu": _gpu_samples(trace) if trace.is_file() else {"status": "unavailable"}})
    return {"schema": "ai4science.performance.v2", "root": str(root.resolve()), "records": rows}


def _q(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))] if values else None


def agents(root: Path) -> dict:
    """Per-agent LLM activity from events.jsonl: calls, wall time, queue time, retries, fallbacks, tokens."""
    from .jsonl import read_jsonl
    per = defaultdict(lambda: {"calls": 0, "ok": 0, "seconds": [], "queue_s": 0.0, "retries": 0, "fallbacks": 0,
                               "input_tokens": 0, "output_tokens": 0, "models": set()})
    for e in read_jsonl(Path(root) / "agents" / "events.jsonl"):
        if e.get("kind") != "llm_call":
            continue
        # Calls logged before agent ids existed count as one agent per role, branch and cycle.
        key = (e.get("role"), e.get("branch", "campaign"), e.get("cycle"), e.get("agent") or e.get("role"))
        a = per[key]
        a["calls"] += 1
        a["ok"] += bool(e.get("ok"))
        a["seconds"].append(float(e.get("seconds") or 0))
        a["queue_s"] += float(e.get("queue_s") or 0)
        a["retries"] += max(0, int(e.get("attempts") or 1) - 1)
        a["fallbacks"] += bool(e.get("fallback"))
        a["input_tokens"] += int(e.get("input_tokens") or 0)
        a["output_tokens"] += int(e.get("output_tokens") or 0)
        if e.get("model"):
            a["models"].add(e["model"])
    rows = []
    for (role, branch, cycle, agent), a in sorted(per.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        rows.append({"role": role, "branch": branch, "cycle": cycle, "agent": agent, "models": sorted(a["models"]),
                     "calls": a["calls"], "ok": a["ok"], "retries": a["retries"], "fallbacks": a["fallbacks"],
                     "wall_seconds": round(sum(a["seconds"]), 2), "median_call_s": _q(a["seconds"], 0.5),
                     "p90_call_s": _q(a["seconds"], 0.9), "queue_seconds": round(a["queue_s"], 2),
                     "input_tokens": a["input_tokens"], "output_tokens": a["output_tokens"],
                     "gpu": "not_applicable (hosted model)"})
    return {"agents": rows}


def report(root: Path) -> dict:
    """performance-report.json: totals by agent role, model, stage and branch; every number is measured."""
    root = Path(root)
    perf, ag = collect(root), agents(root)
    by_role, by_model = defaultdict(lambda: defaultdict(float)), defaultdict(lambda: defaultdict(float))
    call_s = defaultdict(list)
    for a in ag["agents"]:
        r = by_role[a["role"]]
        r["agents"] += 1
        for k in ("calls", "ok", "retries", "fallbacks", "wall_seconds", "queue_seconds", "input_tokens", "output_tokens"):
            r[k] += a[k]
            for m in a["models"]:
                by_model[m][k] += a[k] / max(1, len(a["models"]))
        for m in a["models"]:
            by_model[m]["agents"] += 1
    from .jsonl import read_jsonl
    for e in read_jsonl(root / "agents" / "events.jsonl"):
        if e.get("kind") == "llm_call":
            call_s[e.get("model") or e.get("role")].append(float(e.get("seconds") or 0))
    by_stage = defaultdict(lambda: defaultdict(float))
    gpu_use = defaultdict(list)
    for rec in perf["records"]:
        st = rec.get("stage") or rec.get("kind")
        b = by_stage[st]
        b["records"] += 1
        b["wall_seconds"] += float(rec.get("wall_seconds") or 0)
        b["node_hours"] += float(rec.get("node_hours") or 0)
        res = rec.get("resources") or {}
        b["cpu_seconds"] += float(res.get("cpu_seconds") or 0)
        b["max_rss_gib"] = max(b["max_rss_gib"], float(res.get("max_rss_gib") or 0))
        g = rec.get("gpu") or {}
        if isinstance(g, dict) and g.get("status") == "measured":
            for k in ("use_percent", "vram_percent", "memory_activity_percent"):
                if g.get(k):
                    gpu_use[(st, k)].append(g[k]["mean"])
                    b[f"{k}_max"] = max(b[f"{k}_max"], g[k]["max"])
    for (st, k), v in gpu_use.items():
        by_stage[st][f"{k}_mean"] = round(mean(v), 2)
    for st, b in by_stage.items():
        if b["cpu_seconds"] and b["wall_seconds"]:
            b["cpu_seconds_per_wall_second"] = round(b["cpu_seconds"] / b["wall_seconds"], 2)
    out = {"schema": "ai4science.performance-report.v1", "root": str(root),
           "agents_total": len(ag["agents"]),
           "llm_calls_total": sum(a["calls"] for a in ag["agents"]),
           "by_role": {k: dict(v) for k, v in sorted(by_role.items())},
           "by_model": {k: {**dict(v), "median_call_s": _q(call_s.get(k, []), 0.5), "p90_call_s": _q(call_s.get(k, []), 0.9)}
                        for k, v in sorted(by_model.items())},
           "by_stage": {k: dict(v) for k, v in sorted(by_stage.items())}}
    tmp = root / "performance-report.json.tmp"
    tmp.write_text(json.dumps(out, indent=2, sort_keys=True, default=str) + "\n")
    tmp.replace(root / "performance-report.json")
    (root / "agents" / "performance").mkdir(parents=True, exist_ok=True)
    (root / "agents" / "performance" / "agents.json").write_text(json.dumps(ag, indent=1, default=str) + "\n")
    return out