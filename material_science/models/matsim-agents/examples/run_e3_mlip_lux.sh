#!/usr/bin/env bash
# run_e3_mlip_lux.sh — Lux-native E3-MLIP phosphorene exploration (3 rounds,
# GPU-parallel relaxation via Apptainer + a ROCm/MACE overlay).
#
# Required env vars: MATSIM_AGENTS_REPO, MATSIM_SIF, MATSIM_MACE_OVERLAY,
# MATSIM_MACE_CHECKPOINT, MATSIM_VLLM_BASE_URL, MATSIM_LLM_MODEL,
# the key of the active LLM binding (IGNITE_TOKEN for the default muse-spark; see the key block below). Optional: OUTPUT_DIR, MATSIM_E3_LUX_STRUCTURES_PER_ROUND
# (default 8 -- NOT the upstream 64 or 5000, see recipes/e3-mlip-lux/README.md),
# MATSIM_E3_LUX_GPUS (default 8).
#
# MUST be run on the login node, inside an already-acquired SLURM allocation
# (salloc, not sbatch), e.g.:
#   salloc -A csc709 -p batch -N 1 --gpus-per-node=8 -t 02:00:00 \
#     bash run_e3_mlip_lux.sh
# `salloc <command>` runs <command> on the submitting node (the login node)
# with SLURM_JOB_ID exported, and only dispatches to the allocated compute
# node when the command itself calls `srun` -- which is exactly the split
# this script implements. Do NOT submit this via sbatch: that would place
# the whole script (including the LLM calls) on a compute node. That split was
# made because compute nodes 503'd on POST to the login-node Ignite vLLM proxy
# (a kubectl port-forward limitation); the site default is now the Ignite
# direct URL (sites/lux.yaml muse-spark, key IGNITE_TOKEN), which the owner
# confirmed on 2026-12-15 is reachable from Lux compute nodes. The login-node
# split is kept here unchanged (this script was not re-run on compute nodes).
# MATSIM_VLLM_BASE_URL comes from the campaign binding; for the old login proxy
# use MATSIM_LLM_BINDING=custom with e.g. http://127.0.0.1:18181/v1.
#
# Stage split (see e3_mlip_lux_phosphorene.py's module docstring for why):
#   init/generate/finish stages run here on the login node (CPU-only,
#   LLM-reachable). The relax stage is srun'd onto the compute node with
#   --rocm; it has no LLM or network dependency at all. `srun` itself is
#   not reachable from inside the Apptainer overlay container (confirmed:
#   no /usr/bin/srun, no munge socket), so srun always wraps apptainer from
#   the bare host side, never the other way around.
#
# See recipes/e3-mlip-lux/README.md for the full contract. The earlier
# relax_cell=True slowdown on this material was root-caused to MIOpen's
# NFS-backed JIT cache under 8-way concurrency and is fixed below by
# forcing that cache onto node-local /tmp.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO to a matsim-agents checkout with benchmarks/e3/ (work/e3-generation-feasibility-recovery branch or later)}"
: "${MATSIM_SIF:?set MATSIM_SIF to the ROCm 7.14.1 PyTorch base SIF}"
: "${MATSIM_MACE_OVERLAY:?set MATSIM_MACE_OVERLAY to the MACE/e3nn Apptainer overlay (.img)}"
: "${MATSIM_MACE_CHECKPOINT:?set MATSIM_MACE_CHECKPOINT to the verified MACE-OMAT-0-medium checkpoint path}"
: "${MATSIM_VLLM_BASE_URL:?set MATSIM_VLLM_BASE_URL (rendered from the campaign binding by tools/hpc/campaign_launch.sh, e.g. https://muse-spark.apps.ignite.olcf.ornl.gov/v1)}"
: "${MATSIM_LLM_MODEL:?set MATSIM_LLM_MODEL to the model id of the active LLM binding}"
# The key variable is the active binding's: tools/hpc/campaign_launch.sh sets AI4S_LLM_KEY_ENV (IGNITE_TOKEN for muse-spark and ml4, MATSIM_VLLM_API_KEY for
# the `custom` binding). Run by hand, the first of IGNITE_TOKEN or MATSIM_VLLM_API_KEY that is set is used. This driver talks to an OpenAI-compatible vLLM
# endpoint, so it supports the vllm-provider bindings only (not the claude-*-amazon MAG bindings). Only the NAME and length are ever printed.
LLM_KEY_ENV="${AI4S_LLM_KEY_ENV:-}"
if [ -z "${LLM_KEY_ENV}" ]; then
  for _n in IGNITE_TOKEN MATSIM_VLLM_API_KEY; do if [ -n "${!_n:-}" ]; then LLM_KEY_ENV="${_n}"; break; fi; done
fi
: "${LLM_KEY_ENV:?set the LLM key of the active binding: IGNITE_TOKEN (muse-spark, ml4; or IGNITE_TOKEN_FILE through tools/hpc/campaign_launch.sh) or MATSIM_VLLM_API_KEY (custom)}"
: "${!LLM_KEY_ENV:?set ${LLM_KEY_ENV} (the key of the active LLM binding; never echo it, print only its length)}"
export MATSIM_VLLM_API_KEY="${!LLM_KEY_ENV}"   # the drivers below read this one name; same process tree only
: "${SLURM_JOB_ID:?this script must run inside an active salloc allocation on the login node -- see header comment. Do not submit via sbatch.}"

STRUCTURES_PER_ROUND="${MATSIM_E3_LUX_STRUCTURES_PER_ROUND:-8}"
N_GPUS="${MATSIM_E3_LUX_GPUS:-8}"
OUTPUT_DIR="${OUTPUT_DIR:-${AI4S_OUTPUT_DIR:-$SCRIPT_DIR/results}/e3-mlip-lux-phosphorene-run}"
ROUNDS=3

echo "=== e3-mlip-lux (phosphorene): model=$MATSIM_LLM_MODEL base_url=$MATSIM_VLLM_BASE_URL structures_per_round=$STRUCTURES_PER_ROUND gpus=$N_GPUS output=$OUTPUT_DIR job=$SLURM_JOB_ID ==="

CHECKPOINT_DIR="$(dirname "${MATSIM_MACE_CHECKPOINT}")"
OUTPUT_PARENT="$(dirname "${OUTPUT_DIR}")"

# MIOpen's on-disk JIT kernel cache (a SQLite db) defaults to $HOME/.cache/miopen,
# which is NFS-mounted on Lux. Under relax_cell=True, cell-shape changes trigger
# MACE edge-padding recompiles; with concurrent workers hammering that cache
# over NFS, this caused sustained ~10-12s/step (candidates never converging
# within the 60s per-task budget). Forcing the cache onto node-local /tmp
# eliminates the NFS contention: measured 8/8 converged in 29s total vs. the
# previous 0/8 converged after ~117-128s. See recipes/e3-mlip-lux/README.md.
MIOPEN_CACHE_DIR="/tmp/miopen-cache-e3-mlip-lux-${SLURM_JOB_ID}"

# --- CPU-only stage, runs here on the login node (no --rocm, no srun). ---
run_login_stage() {
  # The key reaches the container through APPTAINERENV_* (environment), never through argv,
  # where it would show up in process listings on the shared login node.
  APPTAINERENV_MATSIM_VLLM_API_KEY="${MATSIM_VLLM_API_KEY}" apptainer exec \
    --overlay "${MATSIM_MACE_OVERLAY}:ro" \
    --bind "${MATSIM_AGENTS_REPO}:${MATSIM_AGENTS_REPO}" \
    --bind "${SCRIPT_DIR}:/e3lux-scripts" \
    --bind "${OUTPUT_PARENT}:${OUTPUT_PARENT}" \
    --env "PYTHONPATH=/opt/mace-pkgs:${MATSIM_AGENTS_REPO}/src:${MATSIM_AGENTS_REPO}" \
    --env "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1" \
    "${MATSIM_SIF}" python3 -u /e3lux-scripts/e3_mlip_lux_phosphorene.py "$@"
}

# --- GPU relax stage, srun'd onto the allocated compute node with --rocm. ---
run_relax_stage() {
  srun --jobid="${SLURM_JOB_ID}" -N1 -n1 --gpus-per-node="${N_GPUS}" --cpu-bind=none \
    apptainer exec --rocm \
      --overlay "${MATSIM_MACE_OVERLAY}:ro" \
      --bind "${MATSIM_AGENTS_REPO}:${MATSIM_AGENTS_REPO}" \
      --bind "${SCRIPT_DIR}:/e3lux-scripts" \
      --bind "${CHECKPOINT_DIR}:${CHECKPOINT_DIR}" \
      --bind "${OUTPUT_PARENT}:${OUTPUT_PARENT}" \
      --env "PYTHONPATH=/opt/mace-pkgs:${MATSIM_AGENTS_REPO}/src:${MATSIM_AGENTS_REPO}" \
      --env "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1" \
      --env "MIOPEN_USER_DB_PATH=${MIOPEN_CACHE_DIR}" \
      --env "MIOPEN_CUSTOM_CACHE_DIR=${MIOPEN_CACHE_DIR}" \
      "${MATSIM_SIF}" python3 -u /e3lux-scripts/e3_mlip_lux_phosphorene.py "$@"
}

set +e
driver_exit=0
run_login_stage --stage init --model "$MATSIM_LLM_MODEL" --base-url "$MATSIM_VLLM_BASE_URL" \
  --output "$OUTPUT_DIR" --structures-per-round "$STRUCTURES_PER_ROUND" --gpus "$N_GPUS"
driver_exit=$?

if [ "$driver_exit" -eq 0 ]; then
  for round in $(seq 1 "$ROUNDS"); do
    round_dir="$OUTPUT_DIR/round-$(printf '%02d' "$round")"
    run_login_stage --stage generate --output "$OUTPUT_DIR" --round "$round" \
      --structures-per-round "$STRUCTURES_PER_ROUND" \
    && run_relax_stage --stage relax --output "$OUTPUT_DIR" --checkpoint "$MATSIM_MACE_CHECKPOINT" \
      --gpus "$N_GPUS" --relax-input "$round_dir/relax/relax_inputs.json" \
      --relax-output "$round_dir/relax/relax_outputs.json" \
    && run_login_stage --stage finish --model "$MATSIM_LLM_MODEL" --base-url "$MATSIM_VLLM_BASE_URL" \
      --output "$OUTPUT_DIR" --round "$round"
    # Capture the real failing stage's exit code -- `|| break` would discard it,
    # since `break`'s own exit status is always 0 regardless of why the loop exited.
    driver_exit=$?
    if [ "$driver_exit" -ne 0 ]; then
      break
    fi
  done
fi
set -e

# When run as an ai4s campaign stage, AI4S_OUTPUT_DIR is the stage's
# artifacts directory; write a schema-compliant result.json there so the
# campaign runner picks it up directly instead of falling back to a generic
# exit-status result (tools/ai4s/stages.py reads AI4S_OUTPUT_DIR/result.json
# verbatim when present).
if [[ -n "${AI4S_OUTPUT_DIR:-}" ]]; then
  apptainer exec --overlay "${MATSIM_MACE_OVERLAY}:ro" --bind "${OUTPUT_DIR}:${OUTPUT_DIR}" --bind "${AI4S_OUTPUT_DIR}:${AI4S_OUTPUT_DIR}" \
    --env "PYTHONPATH=/opt/mace-pkgs" "${MATSIM_SIF}" python3 - \
    "$OUTPUT_DIR/run.json" "$AI4S_OUTPUT_DIR/result.json" \
    "${AI4S_RUN_ID:-e3-mlip-lux-phosphorene}" "${driver_exit}" <<'PY'
import json
import sys

run_json_path, result_json_path, run_id, driver_exit = sys.argv[1:5]
driver_exit = int(driver_exit)

try:
    run = json.load(open(run_json_path))
except FileNotFoundError:
    run = {"status": "error", "rounds": []}

converged = sum(
    1
    for r in run.get("rounds", [])
    for relax in r.get("relaxations", [])
    if relax.get("converged")
)
attempted = sum(len(r.get("relaxations", [])) for r in run.get("rounds", []))
energies = [
    entry["energy_per_atom_eV"]
    for r in run.get("rounds", [])
    for entry in r.get("ranking", [])
    if entry.get("converged")
]

status = "pass" if driver_exit == 0 and run.get("status") == "completed" else "error"
result = {
    "schema_version": "1",
    "run_id": run_id,
    "name": "e3_mlip_lux_phosphorene",
    "status": status,
    "checks": [
        {"name": "driver_exit", "status": "pass" if driver_exit == 0 else "fail", "detail": f"exit={driver_exit}"},
        {"name": "run_completed", "status": "pass" if run.get("status") == "completed" else "fail", "detail": str(run.get("status"))},
    ],
    "metrics": {
        "rounds_completed": {"value": len(run.get("rounds", []))},
        "relaxations_attempted": {"value": attempted},
        "converged_count": {"value": converged},
        "best_energy_per_atom": {"value": min(energies), "unit": "eV/atom"} if energies else {"value": None},
    },
    "artifacts": {
        "run_json": {"path": run_json_path, "required_for_next": False},
    },
    "error": None if status == "pass" else {"type": "DriverFailed", "message": f"driver_exit={driver_exit}, run.status={run.get('status')}"},
}
with open(result_json_path, "w") as fh:
    json.dump(result, fh, indent=2)
PY
fi

exit "$driver_exit"
