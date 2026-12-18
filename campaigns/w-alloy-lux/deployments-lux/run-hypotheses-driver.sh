#!/usr/bin/env bash
# Hypothesis driver: ticks every branch every DRIVER_INTERVAL_S seconds. Exits when the last cycle is scored, when
# every branch is halted, when RUN_ROOT/STOP exists, or when nothing is queued and nothing changed for
# DRIVER_IDLE_TICKS ticks. Runs on a LOGIN node (Lux compute nodes cannot reach the MAG LLM endpoint); stage work
# goes to Slurm. Started and kept alive by driver-watchdog.sh (cron), never by hand:
#   campaigns/w-alloy-lux/deployments-lux/driver-watchdog.sh install
# Under Slurm, hosted LLMs are disabled; lux-local remains enabled.
set -euo pipefail
source "${HOME}/.bashrc" >/dev/null 2>&1 || true
repo="$(cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}" && pwd -P)"
run_id="${SLURM_JOB_ID:-login-$(hostname -s)-$$}"
llm_flag=()
if [[ -n "${SLURM_JOB_ID:-}" && "${MATSIM_LLM_BINDING:-}" != lux-local ]]; then
  llm_flag=(--no-llm)  # compute nodes cannot reach the LLM endpoint
  echo "driver under Slurm: LLM agents disabled (no outbound network on compute nodes)" >&2
fi
[[ -f "${repo}/campaigns/w-alloy-lux/campaign.yaml" ]] || { echo "run from the ai4science-studio checkout" >&2; exit 2; }
campaign="${repo}/campaigns/w-alloy-lux/campaign.yaml"
pin="$(sed -n 's/^  commit: *\([0-9a-f]\{40\}\).*/\1/p' "${campaign}" | head -1)"
# A dedicated engine worktree at the pin: other sessions switching branches in ../matsim-agents cannot change it.
# Only DRIVER_ENGINE overrides it: an inherited MATSIM_AGENTS_REPO from the submitting shell is ignored.
engine="${DRIVER_ENGINE:-$(dirname "${repo}")/matsim-agents-pin-${pin:0:8}}"
[[ "$(git -C "${engine}" rev-parse HEAD 2>/dev/null)" == "${pin}" ]] || {
  echo "FAIL: ${engine} is not a checkout of the pin ${pin}; create it with: git -C ../matsim-agents worktree add --detach ${engine} ${pin}" >&2; exit 7; }
# One run directory per campaign: DarioDemo/runs/<CAMPAIGN_ID> (CAMPAIGN_ID from the watchdog or the environment).
campaign_id="${CAMPAIGN_ID:?set CAMPAIGN_ID (e.g. walloy-20261209)}"
root="${DRIVER_ROOT:-$(dirname "${repo}")/runs/${campaign_id}}"
# The Python of the pin: a frozen venv next to the pinned engine; the shared ../matsim-agents/.venv only as fallback.
py="${engine}/.venv/bin/python"
[[ -x "${py}" ]] || py="$(dirname "${repo}")/matsim-agents/.venv/bin/python"
export MATSIM_AGENTS_REPO="${engine}" MATSIM_PY="${py}"
export AI4S_PYTHON="${repo}/../ci-venv/bin/python" ACCOUNT="${ACCOUNT:-lrn130}" XALT_EXECUTABLE_TRACKING=no
export PYTHONPATH="${repo}/tools:${engine}/src${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="/sw/lux/gcc/14.4.0/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
source "${engine}/deployments/common/hydragnn-env.sh"
hydragnn_export_pythonpath
"${py}" -c 'import torch, torch_scatter, hydragnn; from torch_scatter import scatter; assert scatter(torch.tensor([1., 2.]), torch.tensor([0, 0])).item() == 3.; print("Driver Torch/PyG runtime verified")'
export CAMPAIGN_ROOT="${root}" CAMPAIGN_ID="${campaign_id}" SLURM_JOB_PREFIX="walloy-${campaign_id}"
cd "${repo}"
mkdir -p "${root}/agents" "${root}/logs"

# One driver per campaign, on any login node: a flock on the shared Lustre (mounted with cluster-wide flock).
exec 9> "${root}/agents/driver.lock"
flock -n 9 || { echo "another driver holds ${root}/agents/driver.lock; not starting" >&2; exit 0; }
claimed=0
if "${repo}/tools/hpc/session_claim.sh" claim "driver-${run_id}" "${repo}" --hours 30; then
  claimed=1
else
  echo "FAIL: ${repo} is claimed by another session (tools/hpc/session_claim.sh check ${repo}); not starting" >&2; exit 2
fi
cleanup() {
  [[ "${claimed}" == 1 ]] && "${repo}/tools/hpc/session_claim.sh" release "driver-${run_id}" "${repo}" || true
  [[ -n "${drv_job:-}" ]] && "${MATSIM_PY}" -m campaign_agents settle "${campaign}" --output-dir "${root}" \
    --scope driver --job "${drv_job}" --slurm-job "${SLURM_JOB_ID}" || true
}
trap cleanup EXIT

# Run manifest + Python-environment guard (tools/campaign_agents/env_guard.py); exit 3 = differs from the baseline.
env_rc=0
"${MATSIM_PY}" -m campaign_agents.env_guard record --root "${root}" --repo "${repo}" --engine "${engine}" \
  --run-id "${run_id}" --python "${MATSIM_PY}" || env_rc=$?
if [[ "${env_rc}" == 3 ]]; then
  msg="Python environment differs from the campaign baseline: ${root}/logs/env-drift.diff"
  upgrade="CAMPAIGN_ID=${campaign_id} ${repo}/campaigns/w-alloy-lux/deployments-lux/driver-watchdog.sh accept-env --note '<why>'"
  if [[ "${DRIVER_ALLOW_ENV_DRIFT:-0}" == 1 ]]; then
    echo "WARNING: ${msg}; continuing this once (DRIVER_ALLOW_ENV_DRIFT=1, baseline unchanged)" >&2
  else
    # STOP keeps the watchdog from restarting into the same refusal; accept-env (upgrade) removes it.
    printf 'env drift %s\n%s\nupgrade to it: %s\nor restore the venv and rm this file\n' \
      "$(date -u +%FT%TZ)" "${msg}" "${upgrade}" > "${root}/STOP"
    to="${DRIVER_MAIL_TO:-$(git -C "${repo}" config user.email 2>/dev/null)}"
    [[ -z "${to}" ]] || printf 'Subject: [%s] driver refused: Python environment changed\n\n%s\nupgrade: %s\n' \
      "${campaign_id}" "${msg}" "${upgrade}" | /usr/sbin/sendmail -t "${to}" 2>/dev/null || true
    echo "FAIL: ${msg}; wrote ${root}/STOP" >&2; exit 8
  fi
elif [[ "${env_rc}" != 0 ]]; then
  echo "FAIL: run manifest step exited ${env_rc}" >&2; exit "${env_rc}"
fi

# The driver's own node-hours go through the ledger like any stage (scope driver, settled at exit).
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  drv_job="driver-${SLURM_JOB_ID}-r$(scontrol show job "${SLURM_JOB_ID}" | sed -n 's/.*Restarts=\([0-9]*\).*/\1/p')"
  "${MATSIM_PY}" -m campaign_agents reserve "${campaign}" --output-dir "${root}" --scope driver \
    --job "${drv_job}" --node-hours "$(( (${DRIVER_WALL_S:-81000} + 3599) / 3600 ))" \
    || { echo "driver: budget refused its own reservation" >&2; exit 6; }
fi
notify() {  # notify SUBJECT BODY: mail the owner once per distinct subject per day
  local to="${DRIVER_MAIL_TO:-$(git -C "${repo}" config user.email 2>/dev/null)}" key
  [[ -n "${to}" ]] || return 0
  key="${root}/agents/notified-$(date -u +%F)-$(printf '%s' "$1" | sha1sum | cut -c1-12)"
  [[ -e "${key}" ]] && return 0
  : > "${key}"
  printf 'Subject: [%s] %s\n\n%s\n' "${campaign_id}" "$1" "$2" | /usr/sbin/sendmail -t "${to}" 2>/dev/null || true
}
interval="${DRIVER_INTERVAL_S:-120}" idle_limit="${DRIVER_IDLE_TICKS:-30}" max_requeues="${DRIVER_MAX_REQUEUES:-6}"
budget_alert_ticks=$(( ${DRIVER_BUDGET_ALERT_H:-6} * 3600 / interval ))
default_wall=604800  # login node: one week, then the watchdog restarts it
[[ -n "${SLURM_JOB_ID:-}" ]] && default_wall=81000
deadline=$((SECONDS + ${DRIVER_WALL_S:-${default_wall}}))
idle=0 budget_ticks=0 last=""
while ((SECONDS < deadline)); do
  if [[ -e "${root}/STOP" ]]; then
    echo "$(date -u +%FT%TZ) STOP file present: no new submissions; running jobs finish" >&2
    notify "stopped by STOP file" "$(cat "${root}/STOP" 2>/dev/null)"; exit 0
  fi
  date -u +%FT%TZ > "${root}/agents/driver.heartbeat"
  # ROOT/agents/reservation (name:END_EPOCH) routes every sbatch into the reservation until END; then the normal queue.
  DRIVER_RESERVATION="$(cat "${root}/agents/reservation" 2>/dev/null || true)"
  if [[ -n "${DRIVER_RESERVATION}" && "$(date +%s)" -lt "${DRIVER_RESERVATION#*:}" ]]; then
    export SBATCH_RESERVATION="${DRIVER_RESERVATION%%:*}"
  else
    unset SBATCH_RESERVATION
  fi
  "${MATSIM_PY}" -m campaign_agents hypotheses "${campaign}" --output-dir "${root}" "${llm_flag[@]}"
  verdict="$("${MATSIM_PY}" -m campaign_agents hypotheses-status "${campaign}" --output-dir "${root}")"
  echo "$(date -u +%FT%TZ) ${verdict}"
  case "${verdict%% *}" in
    complete) echo "campaign complete"; notify "campaign complete" "${verdict}"; exit 0 ;;
    halted) echo "every branch is halted or blocked; a person acts" >&2; notify "halted" "${verdict}"; exit 3 ;;
    waiting_budget) budget_ticks=$((budget_ticks + 1))
      ((budget_ticks < budget_alert_ticks)) || notify "waiting for budget" "${verdict}" ;;
    *) budget_ticks=0 ;;
  esac
  # Jobs in the queue or a budget wait are progress; only an idle campaign that stops changing ends the driver.
  if [[ "${verdict%% *}" == idle && "${verdict}" == "${last}" ]]; then idle=$((idle + 1)); else idle=0; fi
  last="${verdict}"
  ((idle < idle_limit)) || { echo "no job queued and no branch changed state in ${idle} ticks; stopping" >&2
                             notify "idle, stopped" "${verdict}"; exit 4; }
  sleep "${interval}"
done
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "login driver reached its wall time; the watchdog restarts it" >&2; exit 0; }
restarts="$(scontrol show job "${SLURM_JOB_ID}" | sed -n 's/.*Restarts=\([0-9]*\).*/\1/p')"
((${restarts:-0} < max_requeues)) || { echo "reached ${max_requeues} requeues; stopping" >&2; exit 5; }
scontrol requeue "${SLURM_JOB_ID}"
