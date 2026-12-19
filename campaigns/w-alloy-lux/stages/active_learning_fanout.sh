#!/usr/bin/env bash
# Plan or generate the full 20-temperature x 10-agent active-learning fanout.
set -euo pipefail
if [[ "${AL_FANOUT_MODE:-}" == pilot || "${AL_FANOUT_MODE:-}" == worker || "${AL_FANOUT_MODE:-}" == submit || "${1:-}" == --worker || ( -z "${AL_FANOUT_MODE:-}" && "${AL_RUN:-0}" == 1 ) ]]; then
  runtime_python="${MATSIM_AGENTS_REPO:?}/.venv/bin/python"
  [[ -x "${runtime_python}" ]] || runtime_python="$(dirname "${MATSIM_AGENTS_REPO}")/matsim-agents/.venv/bin/python"
  [[ -x "${runtime_python}" ]] || { echo "BLOCKED: production Python unavailable: ${runtime_python}" >&2; exit 7; }
  export MATSIM_PY="${runtime_python}"
fi
source "${AL_STAGE_DIR:-$(dirname "${BASH_SOURCE[0]}")}/_common.sh"
require_engine_pin

pilot_has_time() {
  local deadline="$1" minimum="$2" now="$3"
  [[ ! "${deadline}" =~ ^[0-9]+$ ]] || (( deadline - now >= minimum ))
}

al_runtime_preflight() (
  set -euo pipefail
  source "${PROJECT_ROOT}/deployments/common/hydragnn-env.sh"
  hydragnn_export_pythonpath
  export LD_LIBRARY_PATH="/sw/lux/gcc/14.4.0/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  "${MATSIM_PY}" -c 'import sys, torch, torch_scatter, hydragnn; print("AL runtime verified:", sys.executable, torch_scatter.__file__, hydragnn.__file__)'
)

al_device_preflight() (
  set -euo pipefail
  export LD_LIBRARY_PATH="/sw/lux/gcc/14.4.0/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  output="${PERF_DIR:?}/runtime-${SLURM_ARRAY_JOB_ID:-manual}_${SLURM_ARRAY_TASK_ID:-0}.json"
  "${MATSIM_PY}" "${PROJECT_ROOT}/deployments/common/qualify_torch_pyg_device.py" --device cuda --output "${output}"
)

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
    al_runtime_preflight || { echo "BLOCKED: AL dependency preflight failed; no pilots submitted" >&2; exit 7; }
    [[ -f "${FANOUT}/fanout-plan.json" ]] || "${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${FANOUT}" --generate
    # Shard agents run beside the pilots, not before them: a shard without cap.json uses the planned pyramid.
    mkdir -p "${OUTPUT_DIR}/logs"
    PYTHONPATH="${STAGE_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" setsid flock -n "${FANOUT}/.al-shards.lock" \
      "${MATSIM_PY}" -m campaign_agents al-shards "${CAMPAIGN}" "${AL_CYCLE:-1}" --output-dir "${OUTPUT_DIR}" \
      --data "${FANOUT}" </dev/null >> "${OUTPUT_DIR}/logs/al-shards-cycle${AL_CYCLE:-1}.log" 2>&1 &
    : "${ACCOUNT:?set ACCOUNT in the site environment}"
    : "${BUDGET_RESERVED:?coordinator must reserve node-hours before execute}"
    [[ "${BUDGET_RESERVED}" == 1 ]] || { echo "BLOCKED: coordinator did not reserve the campaign node-hour budget" >&2; exit 5; }
    export AL_STAGE_DIR="${STAGE_DIR}"
    mkdir -p "${FANOUT}/pilot-scripts"
    pilot_script="${FANOUT}/pilot-scripts/$(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1).sh"
    if [[ ! -f "${pilot_script}" ]]; then
      pilot_tmp="$(mktemp "${FANOUT}/pilot-scripts/.pilot-XXXXXX")"
      cp "${BASH_SOURCE[0]}" "${pilot_tmp}"
      chmod 755 "${pilot_tmp}"
      mv "${pilot_tmp}" "${pilot_script}"
    fi
    mkdir -p "${OUTPUT_DIR}/logs" "${FANOUT}/claims"
    # Pool sizes from campaign.yaml active_learning.pilots; their total must equal the reservation.
    pools="$("${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${FANOUT}" --pilot-pools "${BUDGET_NODE_HOURS:-0}")" || exit 5
    gate_phase="$("${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${FANOUT}" --gate)" || exit 5
    if [[ "${gate_phase}" == complete ]]; then
      exec "${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${FANOUT}" --collect "${OUTPUT_DIR}/al-labels"
    fi
    # Keep the record across coordinator retries. Truncating it made every retry resubmit tiers whose
    # earlier array jobs were still queued. Each array task counts against the association's
    # MaxSubmitJobs limit, which is where AssocMaxSubmitJobLimit came from.
    touch "${FANOUT}/submitted-jobs.txt"
    # Pilots already submitted for a tier. Lines are 'tier job [count]'. An old two-field line was a full array.
    submitted_pilots() {
      awk -v t="$1" -v p="$2" '$1==t{s+=($3==""?p:$3)} END{print s+0}' "${FANOUT}/submitted-jobs.txt"
    }
    # Free MaxSubmitJobs slots for this user/account. Every pending or running array task counts as one job.
    # -1 means the limit is unknown; the sbatch refusal path below still applies.
    submit_headroom() {
      local lim used
      lim="${AL_MAX_SUBMIT_JOBS:-$(sacctmgr -nP show assoc where user="${USER}" account="${ACCOUNT}" format=MaxSubmit </dev/null 2>/dev/null | awk -F'|' '$1~/^[0-9]+$/{print $1; exit}')}"
      [[ -n "${lim}" ]] || { echo -1; return 0; }
      # Count every pending or running task of this user, on all accounts. On Lux the submit limit can be
      # a user or QOS limit shared by ven136, csc709 and lrn130. Counting only -A lrn130 then overstates
      # the headroom, and sbatch refuses arrays the check had allowed. A user-wide count can only lower the
      # headroom, so it never submits more than before.
      used="$(squeue -h -r -u "${USER}" -o %i </dev/null 2>/dev/null | wc -l)"
      echo $(( lim - used ))
    }
    deferred=0 no_room=0
    # Bounded wait-and-retry only for the submit-limit rejection. Any other sbatch error fails at once.
    # Default one attempt: the coordinator retries a submit-limit refusal next tick; sleeping here stalls the driver.
    submit_with_backoff() {
      local tries="${AL_SUBMIT_RETRIES:-1}" wait_s="${AL_SUBMIT_WAIT_S:-300}" out rc i errf
      errf="$(mktemp)"
      for ((i = 1; i <= tries; i++)); do
        rc=0; out="$(sbatch "$@" 2>"${errf}")" || rc=$?
        cat "${errf}" >&2
        if (( rc == 0 )); then rm -f "${errf}"; printf '%s\n' "${out}" | tail -n1; return 0; fi
        grep -qE 'AssocMaxSubmitJobLimit|QOSMaxSubmitJob|job submit limit' "${errf}" || { rm -f "${errf}"; return "${rc}"; }
        (( i < tries )) || break
        echo "submit limit reached (attempt ${i}/${tries}); waiting ${wait_s} s for queued jobs to drain" >&2
        sleep "${wait_s}"
      done
      rm -f "${errf}"
      echo "sbatch: error: AssocMaxSubmitJobLimit (still reached after ${tries} attempt(s)); the coordinator retries" >&2
      return 75
    }
    # Max's 1 s rocm-smi wrapper is opt-in (AI4S_GPU_WRAPPER=1); Studio's Omnistat policy (tools/hpc/telemetry.sh) is the default.
    gpu_wrap=(); [[ "${AI4S_GPU_WRAPPER:-0}" != 1 ]] || gpu_wrap=("${STAGE_DIR}/gpu_telemetry_job.sh")
    ai4s_job_wrap active_learning; gpu_wrap=(${AI4S_JOB_WRAP[@]+"${AI4S_JOB_WRAP[@]}"} ${gpu_wrap[@]+"${gpu_wrap[@]}"})
    while read -r tier pilots nodes minutes role; do
      [[ "${gate_phase}" != complete ]] || continue
      [[ "${gate_phase}" != explore || "${role}" == explore ]] || continue
      [[ "${gate_phase}" != dft || "${role}" == dft ]] || continue
      key="${tier}"; [[ "${role}" != explore ]] || key="${tier}-explore"
      done_p="$(submitted_pilots "${key}" "${pilots}")"
      todo=$(( pilots - done_p ))
      if (( todo <= 0 )); then echo "tier ${key}: all ${pilots} pilots already submitted; not resubmitting"; continue; fi
      room="$(submit_headroom)"
      if (( room >= 0 && room < todo )); then todo=$(( room > 0 ? room : 0 )); fi
      deferred=$(( deferred + pilots - done_p - todo ))
      if (( todo <= 0 )); then echo "tier ${key}: no MaxSubmitJobs headroom; ${done_p}/${pilots} pilots submitted, rest deferred" >&2; continue; fi
      [[ "${BUDGET_RESERVED:-0}" == 1 ]] || PYTHONPATH="${STAGE_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" \
        "${MATSIM_PY}" -m campaign_agents reserve "${CAMPAIGN}" --output-dir "${OUTPUT_DIR}" --scope active_learning \
        --job "al-t${key}-$(date -u +%Y%m%dT%H%M%S)" --node-hours "$(awk -v p=$pilots -v n=$nodes -v m=$minutes 'BEGIN{printf "%.4f", p*n*m/60}')" || exit 5
      dep=(); [[ "${role}" != dft || -z "${explore_job:-}" ]] || dep=("--dependency=after:${explore_job}")
      # The association limit may be inherited (sacctmgr shows it empty, headroom -1): on a submit-limit
      # refusal shrink the array instead of resubmitting the same refused size on every coordinator retry.
      want=${todo} job="" rc=75
      if (( no_room )); then deferred=$(( deferred + want )); echo "tier ${key}: submit limit reached earlier this tick; ${want} pilot(s) deferred" >&2; continue; fi
      while (( todo > 0 )); do
      rc=0
      job="$(submit_with_backoff --parsable ${dep[@]+"${dep[@]}"} --array="${done_p}-$(( done_p + todo - 1 ))" -A "${ACCOUNT}" \
        -p "${PARTITION:-batch}" -N "${nodes}" --gpus-per-node="${GPUS_PER_NODE:-8}" --exclusive \
        -t "${minutes}:00" --time-min="${minutes}:00" -J "${SLURM_JOB_PREFIX:-walloy}-al-t${key}" -o "${OUTPUT_DIR}/logs/al-t${key}-%A_%a.out" \
        -e "${OUTPUT_DIR}/logs/al-t${key}-%A_%a.err" \
        --export="ALL,AL_STAGE_DIR=${STAGE_DIR},AL_FANOUT_DIR=${FANOUT},AL_TIER=${tier},AL_PILOT_ROLE=${role},AL_FANOUT_MODE=pilot,CAMPAIGN_ROOT=${CAMPAIGN_ROOT:-},AL_CLAIM_STALE_S=${AL_CLAIM_STALE_S:-1800},AL_SHARD_RETRIES=${AL_SHARD_RETRIES:-1},PERF_DIR=${OUTPUT_DIR}/agents/performance/gpu/active_learning-t${tier}" \
        ${gpu_wrap[@]+"${gpu_wrap[@]}"} "${pilot_script}")" || rc=$?
      (( rc == 0 )) && break
      (( rc == 75 )) || exit "${rc}"
      if (( todo == 1 )); then no_room=1; todo=0; else todo=$(( todo / 2 )); echo "tier ${key}: submit limit refused the array; retrying with ${todo} pilot(s)" >&2; fi
      done
      (( rc == 0 )) || todo=0
      deferred=$(( deferred + want - todo ))
      if (( todo <= 0 )); then echo "tier ${key}: no MaxSubmitJobs room even for one pilot; ${done_p}/${pilots} pilots submitted, rest deferred" >&2; continue; fi
      [[ "${role}" != explore ]] || explore_job="${job}"
      printf '%s %s %s\n' "${key}" "${job}" "${todo}" >> "${FANOUT}/submitted-jobs.txt"
      echo "submitted tier ${key}: job ${job} (${todo} pilots, now $(( done_p + todo ))/${pilots}, x ${nodes} nodes, ${minutes} min)"
    done <<< "${pools}"
    if (( deferred > 0 )); then
      # A queue-limit deferral is a scheduling wait, not a stage failure. Every pilot already submitted is kept in
      # submitted-jobs.txt, and the deferred count is printed. Exit 75 (EX_TEMPFAIL, the same code submit_with_backoff
      # uses) so the coordinator can tell 'retry later' apart from a real error. The deferral is still reported in full,
      # never dropped (P6). Real sbatch errors keep their own non-zero code above.
      used_now="$(squeue -h -r -u "${USER}" -o %i </dev/null 2>/dev/null | wc -l)"
      echo "DEFERRED: MaxSubmitJobs headroom exhausted (user ${USER} has ${used_now} pending/running array tasks on all accounts; limit ${AL_MAX_SUBMIT_JOBS:-from sacctmgr}); ${deferred} pilot(s) deferred, submitted pilots recorded in ${FANOUT}/submitted-jobs.txt; the coordinator retries" >&2
      exit 75
    fi
    ;;
  collect)
    # After the pilots: merge every shard's labelled frames into one round for the fine-tune stages.
    exec "${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${FANOUT}" --collect "${OUTPUT_DIR}/al-labels"
    ;;
  pilot)
    : "${AL_TIER:?pilot mode requires AL_TIER}"
    al_runtime_preflight || { echo "BLOCKED: AL dependency preflight failed; no shards claimed" >&2; exit 7; }
    al_device_preflight || { echo "BLOCKED: AL GPU preflight failed; no shards claimed" >&2; exit 7; }
    read -r shards agents < <("${MATSIM_PY}" -c 'import json,sys; p=json.load(open(sys.argv[1])); print(len(p["shards"]), p["agents_per_temperature"])' "${AL_FANOUT_DIR}/fanout-plan.json")
    stale_s="${AL_CLAIM_STALE_S:-1800}" retries="${AL_SHARD_RETRIES:-1}"
    # A pilot whose first shards all fail stops and fails its job, so the failure reaches Slurm and the supervisor.
    fail_fast="${AL_PILOT_FAIL_FAST:-3}" ok=0 failed=0
    deadline="${SLURM_JOB_END_TIME:-}"
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
      job_end="$(squeue -j "${SLURM_JOB_ID}" -h -o %e | head -n1)"
      [[ -z "${job_end}" || "${job_end}" == Unknown ]] || deadline="$(date -d "${job_end}" +%s)"
    fi
    export SLURM_JOB_END_TIME="${deadline}"
    claim_min="${AL_PILOT_MIN_REMAINING_SEC:-1200}"
    # explore: MD and selection only, selected labels are left for dft pilots; dft: only shards marked needs-dft.
    role="${AL_PILOT_ROLE:-full}" idle_max="${AL_DFT_PILOT_IDLE_SEC:-5400}" idle_since="$(date +%s)" stop=0
    while (( ! stop )); do
    claimed=0
    for ((index = 0; index < shards; index++)); do
      [[ "${role}" != explore || ! -f "${AL_FANOUT_DIR}/escalation/ledger.json" ]] || break
      [[ -e "${CAMPAIGN_ROOT:-/nonexistent}/STOP" ]] && { echo "STOP file: pilot exits after its current shard" >&2; stop=1; break; }
      if ! pilot_has_time "${deadline}" "${claim_min}" "$(date +%s)"; then
        echo "pilot defers remaining shards: insufficient allocation time" >&2
        stop=1; break
      fi
      claim="${AL_FANOUT_DIR}/claims/t${AL_TIER}-${index}"
      needs_dft="${claim}.needs-dft"
      [[ -f "${claim}/done" ]] && continue
      [[ "${role}" != explore || ! -f "${claim}/explored" ]] || continue
      [[ "${role}" != explore || ! -f "${needs_dft}" ]] || continue
      [[ "${role}" != dft || -f "${needs_dft}" ]] || continue
      if ! mkdir "${claim}" 2>/dev/null; then
        # Re-claim only a shard whose owner stopped heartbeating (pilot killed, node lost) and has retries left.
        beat="$(stat -c %Y "${claim}/heartbeat" 2>/dev/null || stat -c %Y "${claim}")"
        tries="$(cat "${claim}/attempts" 2>/dev/null || echo 1)"
        (( $(date +%s) - beat > stale_s && tries <= retries )) || continue
        echo "re-claiming stale shard t${AL_TIER}-${index} (owner $(cat "${claim}/owner" 2>/dev/null))" >&2
      fi
      echo "${SLURM_ARRAY_JOB_ID:-manual}_${SLURM_ARRAY_TASK_ID:-0}@$(hostname)" > "${claim}/owner"
      claimed=$((claimed + 1))
      echo $(( $(cat "${claim}/attempts" 2>/dev/null || echo 0) + 1 )) > "${claim}/attempts"
      touch "${claim}/heartbeat"
      ( exec >/dev/null 2>&1; while sleep 300; do touch "${claim}/heartbeat"; done ) & beat_pid=$!
      printf -v temp_key 'T%02d' "$((index / agents))"
      printf -v agent_key 'A%03d' "$((index % agents))"
      shard_logs="${AL_FANOUT_DIR}/temperatures/${temp_key}/agents/${agent_key}/tier-${AL_TIER}/logs"
      mkdir -p "${shard_logs}"
      log="$(mktemp "${shard_logs}/worker-${SLURM_ARRAY_JOB_ID:-manual}-${SLURM_ARRAY_TASK_ID:-0}-XXXXXX.log")"
      started="$(date +%s)"
      if AL_FANOUT_MODE=worker SLURM_ARRAY_TASK_ID="${index}" "${BASH_SOURCE[0]}" > "${log}" 2>&1; then
        if "${MATSIM_PY}" - "${AL_FANOUT_DIR}/temperatures/${temp_key}/agents/${agent_key}/tier-${AL_TIER}/run" <<'PY'
import json
import sys
from pathlib import Path
states = Path(sys.argv[1]).glob("iteration_*/state.json")
raise SystemExit(0 if any(json.loads(path.read_text()).get("status") == "deferred" for path in states) else 1)
PY
        then
          kill "${beat_pid}" 2>/dev/null || true; wait "${beat_pid}" 2>/dev/null || true
          rm -f "${claim}/heartbeat"
          tries="$(cat "${claim}/attempts")"
          echo $(( tries > 0 ? tries - 1 : 0 )) > "${claim}/attempts"
          touch -d '@0' "${claim}" 2>/dev/null || true
          if [[ "${role}" == explore ]]; then
            touch "${needs_dft}"
            handoff="${claim}.handoff-${SLURM_JOB_ID:-manual}-${index}"
            mv "${claim}" "${handoff}"
            rm -rf "${handoff}"
            echo "shard ${temp_key}-${agent_key} selected DFT labels; left for a dft pilot" >&2
            ok=$((ok + 1)); continue
          fi
          echo "shard ${temp_key}-${agent_key} deferred; resume in a fresh allocation" >&2
          stop=1; break
        fi
        printf '%s %s %s %s\n' "${started}" "$(date +%s)" "0" "${log}" > "${log%.log}.timing"
        rm -f "${needs_dft}"
        if [[ "${role}" == explore ]]; then touch "${claim}/explored"; else touch "${claim}/done"; fi
        ok=$((ok + 1))
        echo "shard ${temp_key}-${agent_key} tier ${AL_TIER}: ${log}"
      else
        printf '%s %s %s %s\n' "${started}" "$(date +%s)" "1" "${log}" > "${log%.log}.timing"
        # A failed shard is released for one retry by another pilot (attempts counts it).
        rm -f "${claim}/heartbeat"; touch -d '@0' "${claim}" 2>/dev/null || true
        echo "shard ${temp_key}-${agent_key} tier ${AL_TIER} failed (see ${log}); released for retry" >&2
        failed=$((failed + 1))
        printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "${log}" "$(grep -m1 -iE 'error|blocked|traceback' "${log}" | cut -c1-300)" \
          >> "${AL_FANOUT_DIR}/shard-failures.tsv"
      fi
      kill "${beat_pid}" 2>/dev/null || true; wait "${beat_pid}" 2>/dev/null || true
      if (( ok == 0 && failed >= fail_fast )); then
        echo "FAIL-FAST: the first ${failed} shards of this pilot failed and none succeeded; see ${AL_FANOUT_DIR}/shard-failures.tsv" >&2
        exit 7
      fi
    done
    # Only dft pilots wait: explore pilots running beside them hand over shards for labelling.
    [[ "${role}" == dft ]] || break
    (( claimed == 0 )) || idle_since="$(date +%s)"
    left=0; for ((index = 0; index < shards; index++)); do [[ -f "${AL_FANOUT_DIR}/claims/t${AL_TIER}-${index}/done" ]] || left=$((left + 1)); done
    (( left > 0 )) || break
    (( $(date +%s) - idle_since < idle_max )) || { echo "dft pilot: no labelling work for ${idle_max} s; exiting" >&2; break; }
    (( stop )) || sleep "${AL_DFT_PILOT_POLL_SEC:-60}"
    done
    exit 0
    ;;
  worker)
    : "${SLURM_ARRAY_TASK_ID:?worker mode requires SLURM_ARRAY_TASK_ID}"
    : "${AL_TIER:?worker mode requires AL_TIER}"
    index="${SLURM_ARRAY_TASK_ID}"
    agents="$("${MATSIM_PY}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["agents_per_temperature"])' "${AL_FANOUT_DIR}/fanout-plan.json")"
    temp_i=$(( index / agents ))
    agent_i=$(( index % agents ))
    printf -v temp_key 'T%02d' "${temp_i}"
    printf -v agent_key 'A%03d' "${agent_i}"
    run="${AL_FANOUT_DIR}/temperatures/${temp_key}/agents/${agent_key}/tier-${AL_TIER}"
    [[ -f "${run}/.stop" ]] && { echo "shard ${temp_key}-${agent_key}: its agent stopped AL ($(cat "${run}/.stop"))"; exit 0; }
    explore=; [[ "${AL_PILOT_ROLE:-full}" != explore ]] || explore=1
    # Structures are built here, at runtime, for this cycle only.
    config="$("${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${AL_FANOUT_DIR}" \
      --prepare "${temp_key}-${agent_key}" "${AL_TIER}" "${AL_CYCLE:-1}" ${explore:+--explore})"
    # The branch's 10 fine-tuned members (AL_MODEL_0..9, AL_CHECKPOINT), written by finetune_ensemble.
    ens="${OUTPUT_DIR}/finetune-ensemble/ensemble.env"
    [[ -f "${ens}" ]] || { echo "BLOCKED: ${ens} missing (finetune_ensemble not done)" >&2; exit 3; }
    # shellcheck disable=SC1090
    source "${ens}"
    source "${PROJECT_ROOT}/deployments/common/hydragnn-env.sh"
    hydragnn_export_pythonpath
    # torch_scatter was built with GCC 14 (needs CXXABI_1.3.15; /lib64 has 1.3.13). Any entry point importing hydragnn needs this.
    export LD_LIBRARY_PATH="/sw/lux/gcc/14.4.0/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    echo "AL runtime: python=${MATSIM_PY} gcc_runtime=/sw/lux/gcc/14.4.0/lib64"
    env "LD_LIBRARY_PATH=${LD_LIBRARY_PATH}" "${MATSIM_PY}" -c \
      'import torch; from torch_scatter import scatter; import hydragnn; print("HydraGNN/torch_scatter preflight OK")'
    export MATSIM_QE_GPU_TELEMETRY_DIR="${run}/run/qe-gpu-telemetry"
    npool="$("${MATSIM_PY}" "${PLANNER}" "${CAMPAIGN}" "${ALLOY}" "${AL_FANOUT_DIR}" --npool "${temp_key}-${agent_key}" "${AL_TIER}")"
    [[ -z "${npool}" || -n "${explore}" ]] || export MATSIM_DFT_NPOOL="${npool}"
    # An explore worker's deadline is now: QE refuses every label and the shard is deferred with its selection saved.
    [[ -z "${explore}" ]] || export SLURM_JOB_END_TIME="$(date +%s)"
    matsim_agents active-learning validate-config "${config}"
    exec env "LD_LIBRARY_PATH=${LD_LIBRARY_PATH}" "${MATSIM_PY}" "${STAGE_DIR}/phonon_al.py" "${config}" --tier "${AL_TIER}"
    ;;
  *)
    echo "usage: AL_FANOUT_MODE=plan|generate|submit|collect $0" >&2; exit 2
    ;;
esac