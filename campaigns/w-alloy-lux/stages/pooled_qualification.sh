#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
BASE="${OUTPUT_DIR}/pooled-base"
[[ -f "${BASE}/finetune/handoff.env" ]] || { echo "BLOCKED: pooled fine-tune handoff is missing" >&2; exit 3; }
set -a
source "${BASE}/finetune/handoff.env"
set +a
export OUTPUT_DIR="${BASE}" MATSIM_QUALIFYING_CANDIDATE=1 RUN=1 MATSIM_HYDRAGNN_GATE=1
"${STAGE_DIR}/mlip_qualification.sh"
PYTHONPATH="${STAGE_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" "${MATSIM_PY}" -m campaign_agents promote-model \
  "${STAGE_DIR}/../campaign.yaml" --output-dir "${CAMPAIGN_ROOT}" \
  --data "${BASE}/current-model.env" --labels "${BASE}/mlip-qualification/model-qualification.json"