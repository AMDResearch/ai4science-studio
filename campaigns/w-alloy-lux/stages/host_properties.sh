#!/usr/bin/env bash
# Stage host_properties (stage 3): per element W,Ta,Cr,V,Hf,Mo run the engine `properties` stages
# (E(V), phonons/QHA, surfaces, GSF, GB, dumbbell diffusion) with HydraGNN branch-7 (OMat24).
# Default: `properties plan` per element (login node, no model calls). RUN=1 runs on a GPU allocation (needs approval;
# MATSIM_HYDRAGNN_LOGDIR and MATSIM_HYDRAGNN_CHECKPOINT must be set). ELEMENTS overrides the list.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
require_qualified_model
RENDER="${STAGE_DIR}/render_properties_config.py"
mkdir -p "${OUTPUT_DIR}/logs" "${OUTPUT_DIR}/host"
export MATSIM_HYDRAGNN_LOGDIR="${MATSIM_HYDRAGNN_LOGDIR:-/unset-for-plan}"
rc=0
for el in ${ELEMENTS:-W Ta Cr V Hf Mo}; do
  cfg="${OUTPUT_DIR}/host/${el}.yaml"
  OUTPUT_DIR="${OUTPUT_DIR}/host/${el}" "${MATSIM_PY}" "${RENDER}" host "${el}" "${cfg}"
  use_campaign_model --pattern afm_sublattice "${cfg}" mlip "${el}"   # Cr: AFM sublattices (owner, 2026-12-06)
  if [[ "${RUN:-0}" == 1 ]]; then
    : "${MATSIM_HYDRAGNN_CHECKPOINT:?set MATSIM_HYDRAGNN_CHECKPOINT}"
    [[ -d "${MATSIM_HYDRAGNN_LOGDIR}" ]] || { echo "MATSIM_HYDRAGNN_LOGDIR missing" >&2; exit 2; }
    matsim_agents properties run "${cfg}" 2>&1 | tee "${OUTPUT_DIR}/logs/host-${el}.log" || rc=1
  else
    matsim_agents properties plan "${cfg}" 2>&1 | tee "${OUTPUT_DIR}/logs/host-${el}-plan.log" || rc=1
  fi
done
if [[ "${RUN:-0}" == 1 && -f "${OUTPUT_DIR}/host/W/summary.json" ]]; then
  "${MATSIM_PY}" "${STAGE_DIR}/check_w_literature.py" "${OUTPUT_DIR}/host/W" | tee "${OUTPUT_DIR}/logs/w-literature.log" || true
fi
exit "${rc}"
