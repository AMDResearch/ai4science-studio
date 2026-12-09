"""Run one stage through tools/hpc/campaign_launch.sh, the only launch path (pin, account, DFT and blocked checks)."""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LAUNCHER = REPO / "tools" / "hpc" / "campaign_launch.sh"
# Environment flag that turns each stage script from plan into execute (stage scripts default to plan).
EXECUTE_FLAGS = {
    "dft_1024_scf": {},  # wrapper stage: the launcher adds SUBMIT=1 with --submit
    "finetune": {"BUILD": "1", "SUBMIT_TRAINING": "1"},
    "finetune_ensemble": {"BUILD": "1", "SUBMIT_TRAINING": "1"},
    "active_learning": {"AL_RUN": "1"},
    "mlip_qualification": {"RUN": "1", "MATSIM_HYDRAGNN_GATE": "1", "MATSIM_QUALIFYING_CANDIDATE": "1"},
    "defect_neb_mlip": {"DISPATCH": "1"},
    "defect_migration": {"DISPATCH": "1"},
    "cluster_dynamics": {"SOLVE": "1"},
    "material_classification": {"RUN_MODE": "dispatch"},
    "transmutation_timeline": {"WRITE_DEPLETION": "1"},
}
DEFAULT_EXECUTE = {"RUN": "1"}

HANDOFFS = {
    "mlip_qualification": None,
}


def _load_handoff(path: Path, env: dict[str, str]) -> dict[str, str]:
    if not path.is_file():
        return {}
    result = subprocess.run(
        ["bash", "-c", 'set -a; source "$1"; env -0', "campaign-handoff", str(path)],
        env=env, check=True, capture_output=True,
    )
    values = {}
    for item in result.stdout.split(b"\0"):
        if b"=" in item:
            key, value = item.split(b"=", 1)
            name = key.decode(errors="replace")
            if name.startswith(("MATSIM_HYDRAGNN_", "MATSIM_FT_", "AL_")) or name in {
                "HYDRAGNN_DIR", "PW_BIN", "PW_WRAPPER", "PSEUDO_DIR", "AL_BENCH_DIR",
                "AL_REFERENCE_MANIFEST", "AL_SEED_FILES",
            }:
                values[name] = value.decode(errors="replace")
    return values


def run_stage(campaign_yaml: Path, sid: str, *, output_dir: Path, execute: bool, env_extra: dict | None = None,
              log_dir: Path) -> tuple[int, Path]:
    env = dict(os.environ, OUTPUT_DIR=str(output_dir))
    if execute and sid in HANDOFFS and HANDOFFS[sid]:
        env.update(_load_handoff(Path(output_dir) / HANDOFFS[sid], env))
    if execute and sid == "mlip_qualification":
        env["MATSIM_HYDRAGNN_LOGDIR"] = os.environ.get(
            "MATSIM_HYDRAGNN_LOGDIR", campaign_start_model(campaign_yaml.parent)
        )
        env.setdefault("MATSIM_HYDRAGNN_CHECKPOINT", "ft_model.pk")
        env["MATSIM_FT_DATA"] = os.environ.get(
            "MATSIM_FT_DATA", campaign_input(campaign_yaml.parent, "MATSIM_FT_DATA")
        )
    if execute and sid == "active_learning":
        for handoff in ("finetune-ensemble/ensemble.env", "agents/al-agent/next-cycle.env"):
            env.update(_load_handoff(Path(output_dir) / handoff, env))
    if execute and sid == "finetune_ensemble":
        env["BUDGET_RESERVED"] = "1"
        env["BUDGET_NODE_HOURS"] = "8"
    if execute and sid == "finetune":
        env["BUDGET_RESERVED"] = "1"
        env["BUDGET_NODE_HOURS"] = "4"
        # Cycle 1 has no labelled round of its own: train on the starting model's training set.
        if not os.environ.get("FT_ROUNDS") and not any(Path(output_dir).rglob("labelled.extxyz")):
            env.setdefault("FT_DATA", campaign_input(campaign_yaml.parent, "MATSIM_FT_DATA"))
            env.setdefault("BUILD", "0")
            env["FT_PREBUILT_DATA"] = "1"
    cmd = [str(LAUNCHER), str(campaign_yaml), "--stage", sid]
    if execute:
        env.update(EXECUTE_FLAGS.get(sid, DEFAULT_EXECUTE))
        cmd.append("--submit")
    env.update(env_extra or {})
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{sid}.{'execute' if execute else 'plan'}"
    attempt = 1
    while True:
        log = log_dir / f"{stem}.{attempt:04d}.log"
        try:
            fh = log.open("x")
            break
        except FileExistsError:
            attempt += 1
    with fh:
        started = datetime.now(timezone.utc).isoformat()
        before = time.monotonic()
        try:
            rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO, check=False).returncode
        finally:
            record = {"stage": sid, "mode": "execute" if execute else "plan", "log": str(log),
                      "started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(),
                      "wall_seconds": time.monotonic() - before, "exit_code": locals().get("rc")}
            log.with_suffix(".timing.json").write_text(json.dumps(record, indent=2) + "\n")
    return rc, log


def campaign_start_model(campaign_dir: Path) -> str:
    return campaign_input(campaign_dir, "FT_INIT")


def campaign_input(campaign_dir: Path, name: str) -> str:
    import yaml
    data = yaml.safe_load((campaign_dir / "campaign.yaml").read_text())
    return data["inputs"][name]["default"]
