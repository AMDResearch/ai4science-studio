"""Run one stage through tools/hpc/campaign_launch.sh, the only launch path (pin, account, DFT and blocked checks)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LAUNCHER = REPO / "tools" / "hpc" / "campaign_launch.sh"
# Environment flag that turns each stage script from plan into execute (stage scripts default to plan).
EXECUTE_FLAGS = {
    "dft_1024_scf": {},  # wrapper stage: the launcher adds SUBMIT=1 with --submit
    "finetune": {"BUILD": "1"},
    "finetune_ensemble": {"BUILD": "1"},
    "mlip_qualification": {"RUN": "1", "MATSIM_HYDRAGNN_GATE": "1", "MATSIM_QUALIFYING_CANDIDATE": "1"},
    "defect_neb_mlip": {"DISPATCH": "1"},
    "cluster_dynamics": {"SOLVE": "1"},
    "material_classification": {"RUN_MODE": "dispatch"},
    "transmutation_timeline": {"WRITE_DEPLETION": "1"},
}
DEFAULT_EXECUTE = {"RUN": "1"}

HANDOFFS = {
    "mlip_qualification": "finetune/handoff.env",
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
            if name.startswith(("MATSIM_HYDRAGNN_", "MATSIM_FT_", "AL_MODEL_", "AL_CHECKPOINT")):
                values[name] = value.decode(errors="replace")
    return values


def run_stage(campaign_yaml: Path, sid: str, *, output_dir: Path, execute: bool, env_extra: dict | None = None,
              log_dir: Path) -> tuple[int, Path]:
    env = dict(os.environ, OUTPUT_DIR=str(output_dir))
    if execute and sid in HANDOFFS:
        env.update(_load_handoff(Path(output_dir) / HANDOFFS[sid], env))
    if execute and sid == "active_learning":
        for handoff in ("finetune-ensemble/ensemble.env", "agents/al-agent/next-cycle.env"):
            env.update(_load_handoff(Path(output_dir) / handoff, env))
    cmd = [str(LAUNCHER), str(campaign_yaml), "--stage", sid]
    if execute:
        env.update(EXECUTE_FLAGS.get(sid, DEFAULT_EXECUTE))
        cmd.append("--submit")
    env.update(env_extra or {})
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{sid}.{'execute' if execute else 'plan'}.log"
    with log.open("w") as fh:
        rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO).returncode
    return rc, log
