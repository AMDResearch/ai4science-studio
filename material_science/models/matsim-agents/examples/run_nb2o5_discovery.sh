#!/usr/bin/env bash
# run_nb2o5_discovery.sh — run the 3-round Nb2O5 discovery smoke test.
#
# Required env vars: MATSIM_AGENTS_REPO, MATSIM_VENV, MATSIM_VLLM_BASE_URL,
# MATSIM_LLM_MODEL, and the key of the active LLM binding (IGNITE_TOKEN for muse-spark and ml4; MATSIM_VLLM_API_KEY for custom). Optional: OUTPUT_DIR (defaults
# under AI4S_OUTPUT_DIR when run inside an ai4s campaign stage).
#
# See recipes/nb2o5-discovery/README.md for the full contract.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO to a matsim-agents checkout}"
: "${MATSIM_VENV:?set MATSIM_VENV to a venv with matsim-agents deps installed}"
: "${MATSIM_VLLM_BASE_URL:?set MATSIM_VLLM_BASE_URL (rendered from the campaign binding by tools/hpc/campaign_launch.sh, e.g. https://ml4.apps.ignite.olcf.ornl.gov/v1)}"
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

OUTPUT_DIR="${OUTPUT_DIR:-${AI4S_OUTPUT_DIR:-$SCRIPT_DIR/results}/nb2o5-run}"

export PYTHONPATH="$MATSIM_AGENTS_REPO/src"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "=== nb2o5-discovery: model=$MATSIM_LLM_MODEL base_url=$MATSIM_VLLM_BASE_URL output=$OUTPUT_DIR ==="

set +e
"$MATSIM_VENV/bin/python" -u "$SCRIPT_DIR/nb2o5_iterative_discovery.py" \
  --model "$MATSIM_LLM_MODEL" \
  --base-url "$MATSIM_VLLM_BASE_URL" \
  --output "$OUTPUT_DIR"
driver_exit=$?
set -e

# When run as an ai4s campaign stage, AI4S_OUTPUT_DIR is the stage's
# artifacts directory; write a schema-compliant result.json there so the
# campaign runner picks it up directly instead of falling back to a generic
# exit-status result (tools/ai4s/stages.py reads AI4S_OUTPUT_DIR/result.json
# verbatim when present).
if [[ -n "${AI4S_OUTPUT_DIR:-}" ]]; then
  "$MATSIM_VENV/bin/python" - "$OUTPUT_DIR/run.json" "$AI4S_OUTPUT_DIR/result.json" \
    "${AI4S_RUN_ID:-nb2o5-discovery}" "${driver_exit}" <<'PY'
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
    "name": "nb2o5_discovery",
    "status": status,
    "checks": [
        {"name": "driver_exit", "status": "pass" if driver_exit == 0 else "fail", "detail": f"exit={driver_exit}"},
        {"name": "run_completed", "status": "pass" if run.get("status") == "completed" else "fail", "detail": str(run.get("status"))},
    ],
    "metrics": {
        "rounds_completed": {"value": len(run.get("rounds", []))},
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
