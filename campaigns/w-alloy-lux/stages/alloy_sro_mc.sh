#!/usr/bin/env bash
# Stage alloy_sro_mc (stage 4): six-species (W,Ta,Cr,V,Hf,Mo) pair-model fit (two-shell, ridge + leave-one-out) and lattice MC
# with Warren-Cowley SRO, using HydraGNN branch-7. NO cluster expansion at the engine pin: only the generic pair model.
# Default: plan only. RUN=1 runs on a GPU allocation (approval). Set LATTICE_A to the W a0 from host_properties.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
require_qualified_model
mkdir -p "${OUTPUT_DIR}/logs" "${OUTPUT_DIR}/alloy"
export MATSIM_HYDRAGNN_LOGDIR="${MATSIM_HYDRAGNN_LOGDIR:-/unset-for-plan}"
if [[ -z "${LATTICE_A:-}" && -f "${OUTPUT_DIR}/host/W/equilibrium.json" ]]; then
  LATTICE_A="$("${MATSIM_PY}" -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["lattice_parameter_A"])' "${OUTPUT_DIR}/host/W/equilibrium.json")"
  export LATTICE_A
fi
CFG="${OUTPUT_DIR}/alloy/alloy-sro.yaml"
OUTPUT_DIR="${OUTPUT_DIR}/alloy/out" "${MATSIM_PY}" "${STAGE_DIR}/render_properties_config.py" alloy "${CFG}"
use_campaign_model --pattern random_signs "${CFG}" mlip W Ta Cr V Hf Mo   # Cr: seeded DLM (owner, 2026-12-06)
if [[ "${RUN:-0}" == 1 ]]; then
  : "${MATSIM_HYDRAGNN_CHECKPOINT:?set MATSIM_HYDRAGNN_CHECKPOINT}"
  matsim_agents properties run "${CFG}" 2>&1 | tee "${OUTPUT_DIR}/logs/alloy-sro.log"
else
  matsim_agents properties plan "${CFG}" 2>&1 | tee "${OUTPUT_DIR}/logs/alloy-sro-plan.log"
fi
echo "alloy_sro_mc model: two-shell PAIR cluster expansion (engine PairModel, ridge fit, leave-one-out); multi-body terms are absent."
if [[ "${RUN:-0}" == 1 ]]; then
  THR="$("${MATSIM_PY}" -I -c 'import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))["max_loo_meV_atom"])' "${STAGE_DIR}/../config/alloy-sro-six-element-lux.yaml")"
  "${MATSIM_PY}" -I "${STAGE_DIR}/check_alloy_fit.py" "${OUTPUT_DIR}/alloy/out/alloy.json" "${THR}" | tee "${OUTPUT_DIR}/logs/alloy-fit-check.log" || echo "WARNING: MC flagged unqualified; see alloy-qualification.json"
fi
