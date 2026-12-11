#!/usr/bin/env bash
# Qualify the pooled-cycle candidate, then promote it campaign-wide only if it beats the incumbent on the
# never-trained test frames (POOL_TEST_FRAMES). Replaced models stay in CAMPAIGN_ROOT/models/archive.
set -euo pipefail
export MATSIM_QUALIFYING_CANDIDATE=1
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
BASE="${OUTPUT_DIR}/pooled-base"
[[ -f "${BASE}/finetune/handoff.env" ]] || { echo "BLOCKED: pooled fine-tune handoff is missing" >&2; exit 3; }
[[ "${RUN:-0}" == 1 ]] || { echo "plan: qualify ${BASE}/finetune, then promote-model against ${POOL_TEST_FRAMES:-unset}"; exit 0; }
set -a
source "${BASE}/finetune/handoff.env"
set +a
DEMO="$(cd "${STAGE_DIR}/../../../.." && pwd)"
export HYDRAGNN_DIR="${HYDRAGNN_DIR:-${DEMO}/HydraGNN-e4b-frozen-81d5b883}"
OUTPUT_DIR="${BASE}" MATSIM_HYDRAGNN_GATE=1 "${STAGE_DIR}/mlip_qualification.sh"
PYTHONPATH="${STAGE_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" "${MATSIM_PY}" -m campaign_agents promote-model \
  "${STAGE_DIR}/../campaign.yaml" "${POOL_TEST_FRAMES:?coordinator sets the held-out test frames}" \
  --output-dir "${CAMPAIGN_ROOT:?}" --data "${BASE}/current-model.env" \
  --labels "${BASE}/mlip-qualification/model-qualification.json" --init "${POOL_BASELINE_MODEL:?}"
