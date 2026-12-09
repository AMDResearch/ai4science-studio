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
# The coordinator's execute flag; an explicit AL_FANOUT_MODE (pilot/worker inside the jobs) wins.
[[ -z "${AL_FANOUT_MODE:-}" && "${AL_RUN:-0}" == 1 ]] && MODE=submit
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
    # A reuse branch takes the labels of the cycle's label source and submits nothing.
    if [[ -n "${AL_LABEL_SOURCE:-}" ]]; then
      src="${AL_LABEL_SOURCE}/al-labels"
      [[ -f "${src}/labelled.extxyz" && -f "${src}/manifest.json" ]] || {
        echo "waiting: label source ${AL_LABEL_SOURCE} has no collected labels yet" >&2; exit 3; }
      mkdir -p "${OUTPUT_DIR}/al-labels"
      cp -f "${src}/labelled.extxyz" "${src}/manifest.json" "${OUTPUT_DIR}/al-labels/"
      echo "reused AL labels of ${AL_LABEL_SOURCE}"; exit 0
    fi
    [[ -f "${FANOUT}/fanout-plan.json" ]] || "${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${FANOUT}" --generate
    PYTHONPATH="${STAGE_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" "${MATSIM_PY}" -m campaign_agents al-shards \
      "${CAMPAIGN}" "${AL_CYCLE:-1}" --output-dir "${OUTPUT_DIR}" --data "${FANOUT}"
    : "${ACCOUNT:?set ACCOUNT in the site environment}"
    : "${BUDGET_RESERVED:?coordinator must reserve node-hours before execute}"
    [[ "${BUDGET_RESERVED}" == 1 ]] || { echo "BLOCKED: coordinator did not reserve the campaign node-hour budget" >&2; exit 5; }
    mkdir -p "${OUTPUT_DIR}/logs" "${FANOUT}/claims"
    # Pool sizes from campaign.yaml active_learning.pilots; their total must equal the reservation.
    pools="$("${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${FANOUT}" --pilot-pools "${BUDGET_NODE_HOURS:-0}")" || exit 5
    : > "${FANOUT}/submitted-jobs.txt"
    while read -r tier pilots nodes hours; do
      [[ "${BUDGET_RESERVED:-0}" == 1 ]] || PYTHONPATH="${STAGE_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" \
        "${MATSIM_PY}" -m campaign_agents reserve "${CAMPAIGN}" --output-dir "${OUTPUT_DIR}" --scope active_learning \
        --job "al-t${tier}-$(date -u +%Y%m%dT%H%M%S)" --node-hours "$((pilots * nodes * hours))" || exit 5
      job="$(sbatch --parsable --array="0-$(( pilots - 1 ))" -A "${ACCOUNT}" \
        -p "${PARTITION:-batch}" -N "${nodes}" --gpus-per-node="${GPUS_PER_NODE:-8}" --exclusive \
        -t "${hours}:00:00" --time-min="${AL_TIME_MIN_H:-${hours}}:00:00" -J "${SLURM_JOB_PREFIX:-walloy}-al-t${tier}" -o "${OUTPUT_DIR}/logs/al-t${tier}-%A_%a.out" \
        -e "${OUTPUT_DIR}/logs/al-t${tier}-%A_%a.err" \
        --export="ALL,AL_FANOUT_DIR=${FANOUT},AL_TIER=${tier},AL_FANOUT_MODE=pilot,CAMPAIGN_ROOT=${CAMPAIGN_ROOT:-},AL_CLAIM_STALE_S=${AL_CLAIM_STALE_S:-1800},AL_SHARD_RETRIES=${AL_SHARD_RETRIES:-1}" "${STAGE_DIR}/active_learning_fanout.sh")"
      printf '%s %s\n' "${tier}" "${job}" >> "${FANOUT}/submitted-jobs.txt"
      echo "submitted tier ${tier}: job ${job} (${pilots} pilots x ${nodes} nodes, ${hours} h)"
    done <<< "${pools}"
    ;;
  collect)
    # After the pilots: merge every shard's labelled frames into one round for the fine-tune stages.
    [[ -n "${AL_LABEL_SOURCE:-}" ]] && exec env -u AL_FANOUT_MODE AL_RUN=1 "${BASH_SOURCE[0]}"
    exec "${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${FANOUT}" --collect "${OUTPUT_DIR}/al-labels"
    ;;
  pilot)
    : "${AL_TIER:?pilot mode requires AL_TIER}"
    shards="$("${MATSIM_PY}" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["shards"]))' "${AL_FANOUT_DIR}/fanout-plan.json")"
    stale_s="${AL_CLAIM_STALE_S:-1800}" retries="${AL_SHARD_RETRIES:-1}"
    for ((index = 0; index < shards; index++)); do
      [[ -e "${CAMPAIGN_ROOT:-/nonexistent}/STOP" ]] && { echo "STOP file: pilot exits after its current shard" >&2; break; }
      claim="${AL_FANOUT_DIR}/claims/t${AL_TIER}-${index}"
      [[ -f "${claim}/done" ]] && continue
      if ! mkdir "${claim}" 2>/dev/null; then
        # Re-claim only a shard whose owner stopped heartbeating (pilot killed, node lost) and has retries left.
        beat="$(stat -c %Y "${claim}/heartbeat" 2>/dev/null || stat -c %Y "${claim}")"
        tries="$(cat "${claim}/attempts" 2>/dev/null || echo 1)"
        (( $(date +%s) - beat > stale_s && tries <= retries )) || continue
        echo "re-claiming stale shard t${AL_TIER}-${index} (owner $(cat "${claim}/owner" 2>/dev/null))" >&2
      fi
      echo "${SLURM_ARRAY_JOB_ID:-manual}_${SLURM_ARRAY_TASK_ID:-0}@$(hostname)" > "${claim}/owner"
      echo $(( $(cat "${claim}/attempts" 2>/dev/null || echo 0) + 1 )) > "${claim}/attempts"
      touch "${claim}/heartbeat"
      ( exec >/dev/null 2>&1; while sleep 300; do touch "${claim}/heartbeat"; done ) & beat_pid=$!
      printf -v temp_key 'T%02d' "$((index / 10))"
      printf -v agent_key 'A%02d' "$((index % 10))"
      shard_logs="${AL_FANOUT_DIR}/temperatures/${temp_key}/agents/${agent_key}/tier-${AL_TIER}/logs"
      mkdir -p "${shard_logs}"
      log="$(mktemp "${shard_logs}/worker-${SLURM_ARRAY_JOB_ID:-manual}-${SLURM_ARRAY_TASK_ID:-0}-XXXXXX.log")"
      started="$(date +%s)"
      if AL_FANOUT_MODE=worker SLURM_ARRAY_TASK_ID="${index}" "${BASH_SOURCE[0]}" > "${log}" 2>&1; then
        printf '%s %s %s %s\n' "${started}" "$(date +%s)" "0" "${log}" > "${log%.log}.timing"
        touch "${claim}/done"
        echo "shard ${temp_key}-${agent_key} tier ${AL_TIER}: ${log}"
      else
        printf '%s %s %s %s\n' "${started}" "$(date +%s)" "1" "${log}" > "${log%.log}.timing"
        # A failed shard is released for one retry by another pilot (attempts counts it).
        rm -f "${claim}/heartbeat"; touch -d '@0' "${claim}" 2>/dev/null || true
        echo "shard ${temp_key}-${agent_key} tier ${AL_TIER} failed (see ${log}); released for retry" >&2
      fi
      kill "${beat_pid}" 2>/dev/null || true; wait "${beat_pid}" 2>/dev/null || true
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
    echo "usage: AL_FANOUT_MODE=plan|generate|submit|collect $0" >&2; exit 2
    ;;
esac