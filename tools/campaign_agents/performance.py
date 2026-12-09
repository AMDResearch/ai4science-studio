"""Read-only timing and measured GPU utilization across campaign branches."""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean

_GPU_USE = re.compile(r"(?:^(\d+):\s*)?GPU\[(\d+)\].*?GPU use \(%\):\s*([\d.]+)", re.MULTILINE)


def _gpu_samples(path: Path) -> dict:
    samples = []
    timestamp = None
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("sample="):
            timestamp = line.partition("=")[2]
        match = _GPU_USE.search(line)
        if match and timestamp is not None:
            samples.append({"at": timestamp, "node_rank": match.group(1), "gpu": int(match.group(2)),
                            "use_percent": float(match.group(3))})
    values = [sample["use_percent"] for sample in samples]
    return {"status": "measured" if values else "unavailable", "source": str(path),
            "mean_gpu_use_percent": mean(values) if values else None,
            "max_gpu_use_percent": max(values) if values else None, "samples": samples}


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
    return {"schema": "ai4science.performance.v1", "root": str(root.resolve()), "records": rows}