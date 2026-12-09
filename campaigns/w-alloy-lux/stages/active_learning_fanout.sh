#!/usr/bin/env bash
# Plan or generate the full 20-temperature x 10-agent active-learning fanout.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin

FANOUT="${OUTPUT_DIR}/active-learning-fanout"
PLANNER="${STAGE_DIR}/active_learning_fanout.py"
CAMPAIGN="${STAGE_DIR}/../campaign.yaml"
ALLOY="${ALLOY_CONFIG}"
MODE="${AL_FANOUT_MODE:-plan}"
[[ "${1:-}" == --worker ]] && MODE=worker
DEMO="$(cd "${STAGE_DIR}/../../../.." && pwd)"
FT1="${DEMO}/runs/hydragnn-finetune-WTaCrVHfMo-k666-e180/training/ft1-partial-20261208"
export PW_BIN="${PW_BIN:-${DEMO}/qe-release-2a3c7844/install-gpu/bin/pw.x}"
export PW_WRAPPER="${PW_WRAPPER:-${MATSIM_AGENTS_REPO}/deployments/lux/launchers/_qe-step-lux.sh}"
export PSEUDO_DIR="${PSEUDO_DIR:-${MATSIM_PSEUDO_DIR:-${DEMO}/pslibrary-1.0.0-pbe-paw}}"
export HYDRAGNN_DIR="${HYDRAGNN_DIR:-${DEMO}/HydraGNN-e4b-frozen-81d5b883}"
export AL_REFERENCE_MANIFEST="${AL_REFERENCE_MANIFEST:-${FT1}/references/manifest.json}"

case "${MODE}" in
  plan)
    exec "${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${FANOUT}"
    ;;
  generate)
    exec "${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${FANOUT}" --generate
    ;;
  submit)
    [[ -f "${FANOUT}/fanout-plan.json" ]] || "${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${FANOUT}" --generate
    PYTHONPATH="${STAGE_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" "${MATSIM_PY}" -m campaign_agents al-shards \
      "${CAMPAIGN}" "${AL_CYCLE:-1}" --output-dir "${OUTPUT_DIR}" --data "${FANOUT}"
    : "${ACCOUNT:?set ACCOUNT in the site environment}"
    : "${BUDGET_RESERVED:?coordinator must reserve node-hours before execute}"
    [[ "${BUDGET_RESERVED}" == 1 ]] || { echo "BLOCKED: coordinator did not reserve the campaign node-hour budget" >&2; exit 5; }
    mkdir -p "${OUTPUT_DIR}/logs" "${FANOUT}/claims"
    # lrn130 counts queued array tasks against 200 submitted jobs: run AL_PILOTS long pilots per tier, each claiming shards.
    for tier in 54 128 250 432 1024; do
      nodes=1
      [[ "${tier}" == 1024 ]] && nodes=16
      job="$(sbatch --parsable --array="0-$(( ${AL_PILOTS:-20} - 1 ))" -A "${ACCOUNT}" \
        -p "${PARTITION:-batch}" -N "${nodes}" --gpus-per-node="${GPUS_PER_NODE:-8}" --exclusive \
        -t "${WALLTIME:-24:00:00}" -o "${OUTPUT_DIR}/logs/al-t${tier}-%A_%a.out" \
        -e "${OUTPUT_DIR}/logs/al-t${tier}-%A_%a.err" \
        --export="ALL,AL_FANOUT_DIR=${FANOUT},AL_TIER=${tier},AL_FANOUT_MODE=pilot" "${STAGE_DIR}/active_learning_fanout.sh")"
      printf '%s %s\n' "${tier}" "${job}" >> "${FANOUT}/submitted-jobs.txt"
      echo "submitted tier ${tier}: job ${job} (${AL_PILOTS:-20} pilots x ${nodes} nodes)"
    done
    ;;
  pilot)
    : "${AL_TIER:?pilot mode requires AL_TIER}"
    for ((index = 0; index < 200; index++)); do
      mkdir "${AL_FANOUT_DIR}/claims/t${AL_TIER}-${index}" 2>/dev/null || continue
      printf -v temp_key 'T%02d' "$((index / 10))"
      printf -v agent_key 'A%02d' "$((index % 10))"
      shard_logs="${AL_FANOUT_DIR}/temperatures/${temp_key}/agents/${agent_key}/tier-${AL_TIER}/logs"
      mkdir -p "${shard_logs}"
      log="$(mktemp "${shard_logs}/worker-${SLURM_ARRAY_JOB_ID:-manual}-${SLURM_ARRAY_TASK_ID:-0}-XXXXXX.log")"
      started="$(date +%s)"
      if AL_FANOUT_MODE=worker SLURM_ARRAY_TASK_ID="${index}" "${BASH_SOURCE[0]}" > "${log}" 2>&1; then
        printf '%s %s %s %s\n' "${started}" "$(date +%s)" "0" "${log}" > "${log%.log}.timing"
        echo "shard ${temp_key}-${agent_key} tier ${AL_TIER}: ${log}"
      else
        printf '%s %s %s %s\n' "${started}" "$(date +%s)" "1" "${log}" > "${log%.log}.timing"
        echo "shard ${temp_key}-${agent_key} tier ${AL_TIER} failed (see ${log}); continuing" >&2
      fi
    done
    ;;
  worker)
    : "${SLURM_ARRAY_TASK_ID:?worker mode requires SLURM_ARRAY_TASK_ID}"
    : "${AL_TIER:?worker mode requires AL_TIER}"
    index="${SLURM_ARRAY_TASK_ID}"
    temp_i=$(( index / 10 ))
    agent_i=$(( index % 10 ))
    printf -v temp_key 'T%02d' "${temp_i}"
    printf -v agent_key 'A%02d' "${agent_i}"
    run="${AL_FANOUT_DIR}/temperatures/${temp_key}/agents/${agent_key}/tier-${AL_TIER}"
    [[ -f "${run}/.stop" ]] && { echo "shard ${temp_key}-${agent_key}: its agent stopped AL ($(cat "${run}/.stop"))"; exit 0; }
    # Structures are built here, at runtime, for this cycle only.
    config="$("${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${AL_FANOUT_DIR}" \
      --prepare "${temp_key}-${agent_key}" "${AL_TIER}" "${AL_CYCLE:-1}")"
    source "${PROJECT_ROOT}/deployments/common/hydragnn-env.sh"
    hydragnn_export_pythonpath
    export MATSIM_QE_GPU_TELEMETRY_DIR="${run}/run/qe-gpu-telemetry"
    matsim_agents active-learning validate-config "${config}"
    exec "${MATSIM_PY}" "${STAGE_DIR}/phonon_al.py" "${config}" --tier "${AL_TIER}"
    ;;
  *)
    echo "usage: AL_FANOUT_MODE=plan|generate|submit $0" >&2; exit 2
    ;;
esac