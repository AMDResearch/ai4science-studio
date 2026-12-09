#!/usr/bin/env bash
# Hypothesis driver: ticks every branch every DRIVER_INTERVAL_S seconds. Exits when the last cycle is scored, when
# every branch is halted, or when nothing is queued and nothing changed for DRIVER_IDLE_TICKS ticks.
# Run it on a LOGIN node: Lux compute nodes have no outbound internet, so the LLM agents (MAG) cannot be reached
# from a batch job. Stage work still goes to Slurm. From the ai4science-studio checkout:
#   tmux new -d -s walloy-driver 'campaigns/w-alloy-lux/deployments-lux/run-hypotheses-driver.sh \
#     >> ../runs/walloy-full-campaign-20261208/logs/hypotheses-driver-login.out 2>&1'
# Under Slurm (no LLM: DRIVER_NO_LLM=1 is forced) it requeues itself up to DRIVER_MAX_REQUEUES times.
set -euo pipefail
source "${HOME}/.bashrc" >/dev/null 2>&1 || true
repo="$(cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}" && pwd -P)"
run_id="${SLURM_JOB_ID:-login-$(hostname -s)-$$}"
llm_flag=()
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  llm_flag=(--no-llm)  # compute nodes cannot reach the LLM endpoint
  echo "driver under Slurm: LLM agents disabled (no outbound network on compute nodes)" >&2
fi
[[ -f "${repo}/campaigns/w-alloy-lux/campaign.yaml" ]] || { echo "submit from the ai4science-studio checkout" >&2; exit 2; }
campaign="${repo}/campaigns/w-alloy-lux/campaign.yaml"
pin="$(sed -n 's/^  commit: *\([0-9a-f]\{40\}\).*/\1/p' "${campaign}" | head -1)"
# A dedicated engine worktree at the pin: other sessions switching branches in ../matsim-agents cannot change it.
# Only DRIVER_ENGINE overrides it: an inherited MATSIM_AGENTS_REPO from the submitting shell is ignored.
engine="${DRIVER_ENGINE:-$(dirname "${repo}")/matsim-agents-pin-${pin:0:8}}"
[[ "$(git -C "${engine}" rev-parse HEAD 2>/dev/null)" == "${pin}" ]] || {
  echo "FAIL: ${engine} is not a checkout of the pin ${pin}; create it with: git -C ../matsim-agents worktree add --detach ${engine} ${pin}" >&2; exit 7; }
root="${DRIVER_ROOT:-${repo}/../runs/walloy-full-campaign-20261208}"
export MATSIM_AGENTS_REPO="${engine}" MATSIM_PY="${MATSIM_PY:-${repo}/../matsim-agents/.venv/bin/python}"
export AI4S_PYTHON="${repo}/../ci-venv/bin/python" ACCOUNT="${ACCOUNT:-lrn130}" XALT_EXECUTABLE_TRACKING=no
export PYTHONPATH="${repo}/tools:${engine}/src${PYTHONPATH:+:${PYTHONPATH}}"
cd "${repo}"
# The worktree the driver runs from is read-only for agent sessions while it runs.
"${repo}/tools/hpc/session_claim.sh" claim "driver-${run_id}" "${repo}" --hours 30 || true
export CAMPAIGN_ROOT="${root}"
# The driver's own node-hours go through the ledger like any stage (scope driver, settled at exit).
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
drv_job="driver-${SLURM_JOB_ID}-r$(scontrol show job "${SLURM_JOB_ID}" | sed -n 's/.*Restarts=\([0-9]*\).*/\1/p')"
"${MATSIM_PY}" -m campaign_agents reserve "${campaign}" --output-dir "${root}" --scope driver \
  --job "${drv_job}" --node-hours "$(( (${DRIVER_WALL_S:-81000} + 3599) / 3600 ))" \
  || { echo "driver: budget refused its own reservation; waiting is not possible without a node" >&2; exit 6; }
settle() { "${MATSIM_PY}" -m campaign_agents settle "${campaign}" --output-dir "${root}" --scope driver \
  --job "${drv_job}" --slurm-job "${SLURM_JOB_ID}" || true; }
trap settle EXIT
fi
interval="${DRIVER_INTERVAL_S:-120}" idle_limit="${DRIVER_IDLE_TICKS:-30}" max_requeues="${DRIVER_MAX_REQUEUES:-6}"
default_wall=604800  # login node: one week, then restart
[[ -n "${SLURM_JOB_ID:-}" ]] && default_wall=81000
deadline=$((SECONDS + ${DRIVER_WALL_S:-${default_wall}}))
idle=0 last=""
while ((SECONDS < deadline)); do
  "${MATSIM_PY}" -m campaign_agents hypotheses "${campaign}" --output-dir "${root}" "${llm_flag[@]}"
  verdict="$("${MATSIM_PY}" -m campaign_agents hypotheses-status "${campaign}" --output-dir "${root}")"
  echo "$(date -u +%FT%TZ) ${verdict}"
  case "${verdict%% *}" in
    complete) echo "campaign complete"; exit 0 ;;
    halted) echo "every branch is halted or blocked; a person acts (no requeue)" >&2; exit 3 ;;
  esac
  # Jobs in the queue or a budget wait are progress; only an idle campaign that stops changing ends the driver.
  if [[ "${verdict%% *}" == idle && "${verdict}" == "${last}" ]]; then idle=$((idle + 1)); else idle=0; fi
  last="${verdict}"
  ((idle < idle_limit)) || { echo "no job queued and no branch changed state in ${idle} ticks; stopping (no requeue)" >&2; exit 4; }
  sleep "${interval}"
done
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "login driver reached DRIVER_WALL_S; restart it to continue" >&2; exit 0; }
restarts="$(scontrol show job "${SLURM_JOB_ID}" | sed -n 's/.*Restarts=\([0-9]*\).*/\1/p')"
((${restarts:-0} < max_requeues)) || { echo "reached ${max_requeues} requeues; stopping" >&2; exit 5; }
scontrol requeue "${SLURM_JOB_ID}"
