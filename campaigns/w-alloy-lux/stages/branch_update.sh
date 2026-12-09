#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
export OUTPUT_DIR="${OUTPUT_DIR}/branch-update"
export FT_DEST="${OUTPUT_DIR}/finetune"
export FT_INIT="${MATSIM_HYDRAGNN_LOGDIR:-${FT_INIT:-}}"
export FT_ROUNDS="${FT_ROUNDS:?coordinator must provide prior-cycle rounds and this branch current AL labels}"
export FT_VALIDATION_SETS=pool-validation
export FT_QE_CONFIGS="${FT_QE_CONFIGS:?coordinator must provide round-0 QE config}"
export BUILD=1 SUBMIT_TRAINING=1
exec "${STAGE_DIR}/finetune.sh"