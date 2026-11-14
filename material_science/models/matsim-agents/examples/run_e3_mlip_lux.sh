#!/usr/bin/env bash
# run_e3_mlip_lux.sh — Lux-native E3-MLIP phosphorene exploration (3 rounds,
# GPU-parallel relaxation via Apptainer + a ROCm/MACE overlay).
#
# Required env vars: MATSIM_AGENTS_REPO, MATSIM_SIF, MATSIM_MACE_OVERLAY,
# MATSIM_MACE_CHECKPOINT, MATSIM_VLLM_BASE_URL, MATSIM_LLM_MODEL,
# MATSIM_VLLM_API_KEY. Optional: OUTPUT_DIR, MATSIM_E3_LUX_STRUCTURES_PER_ROUND
# (default 8 -- NOT the upstream 64 or 5000, see recipes/e3-mlip-lux/README.md),
# MATSIM_E3_LUX_GPUS (default 8).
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
: "${MATSIM_VLLM_BASE_URL:?set MATSIM_VLLM_BASE_URL, e.g. http://127.0.0.1:18180/v1}"
: "${MATSIM_LLM_MODEL:?set MATSIM_LLM_MODEL to muse-spark (or le-chonk)}"
: "${MATSIM_VLLM_API_KEY:?set MATSIM_VLLM_API_KEY to the Ignite proxy bearer key}"

STRUCTURES_PER_ROUND="${MATSIM_E3_LUX_STRUCTURES_PER_ROUND:-8}"
N_GPUS="${MATSIM_E3_LUX_GPUS:-8}"
OUTPUT_DIR="${OUTPUT_DIR:-${AI4S_OUTPUT_DIR:-$SCRIPT_DIR/results}/e3-mlip-lux-phosphorene-run}"

echo "=== e3-mlip-lux (phosphorene): model=$MATSIM_LLM_MODEL base_url=$MATSIM_VLLM_BASE_URL structures_per_round=$STRUCTURES_PER_ROUND gpus=$N_GPUS output=$OUTPUT_DIR ==="

# MIOpen's on-disk JIT kernel cache (a SQLite db) defaults to $HOME/.cache/miopen,
# which is NFS-mounted on Lux. Under relax_cell=True, cell-shape changes trigger
# MACE edge-padding recompiles; with 8 concurrent workers hammering that cache
# over NFS, this caused sustained ~10-12s/step (candidates never converging
# within the 60s per-task budget). Forcing the cache onto node-local /tmp
# eliminates the NFS contention: measured 8/8 converged in 29s total vs. the
# previous 0/8 converged after ~117-128s. See recipes/e3-mlip-lux/README.md.
MIOPEN_CACHE_DIR="/tmp/miopen-cache-e3-mlip-lux-$$"

set +e
apptainer exec --rocm \
  --overlay "${MATSIM_MACE_OVERLAY}:ro" \
  --bind "${MATSIM_AGENTS_REPO}:${MATSIM_AGENTS_REPO}" \
  --bind "${SCRIPT_DIR}:/e3lux-scripts" \
  --bind "$(dirname "${MATSIM_MACE_CHECKPOINT}"):$(dirname "${MATSIM_MACE_CHECKPOINT}")" \
  --env "PYTHONPATH=/opt/mace-pkgs:${MATSIM_AGENTS_REPO}/src:${MATSIM_AGENTS_REPO}" \
  --env "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1" \
  --env "MATSIM_VLLM_API_KEY=${MATSIM_VLLM_API_KEY}" \
  --env "MIOPEN_USER_DB_PATH=${MIOPEN_CACHE_DIR}" \
  --env "MIOPEN_CUSTOM_CACHE_DIR=${MIOPEN_CACHE_DIR}" \
  "${MATSIM_SIF}" python3 -u /e3lux-scripts/e3_mlip_lux_phosphorene.py \
    --model "$MATSIM_LLM_MODEL" \
    --base-url "$MATSIM_VLLM_BASE_URL" \
    --output "$OUTPUT_DIR" \
    --checkpoint "$MATSIM_MACE_CHECKPOINT" \
    --structures-per-round "$STRUCTURES_PER_ROUND" \
    --gpus "$N_GPUS"
driver_exit=$?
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
