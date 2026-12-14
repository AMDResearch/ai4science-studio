#!/usr/bin/env bash
# Automatically plan/submit/collect bounded fine-tune HPO batches after AL collection.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin

DATA="${FT_DATA:-${OUTPUT_DIR}/finetune/data}"
# The coordinator's execute run submits a batch; collect/best are re-runs of this stage.
[[ -z "${HPO_MODE:-}" && "${RUN:-0}" != 1 ]] && HPO_MODE=plan
INIT="${FT_INIT:-${MATSIM_HYDRAGNN_LOGDIR:-}}"
[[ -f "${DATA}/train.extxyz" ]] || { echo "BLOCKED: HPO training data missing at ${DATA}" >&2; exit 3; }
[[ -n "${INIT}" && -f "${INIT}/ft_model.pk" ]] || { echo "BLOCKED: HPO initializer missing: ${INIT:-unset}" >&2; exit 3; }

export PYTHONPATH="${STAGE_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}"
CMD=("${MATSIM_PY}" -m campaign_agents hpo "${STAGE_DIR}/../campaign.yaml" --output-dir "${OUTPUT_DIR}" --data "${DATA}" --init "${INIT}")
case "${HPO_MODE:-submit}" in
  plan) exec "${CMD[@]}" plan ;;
  submit) exec "${CMD[@]}" submit ;;
  collect) exec "${CMD[@]}" collect ;;
  reruns) exec "${CMD[@]}" reruns ;;
  best) exec "${CMD[@]}" best ;;
  *) echo "FAIL: HPO_MODE must be plan, submit, collect, reruns, or best" >&2; exit 2 ;;
esac