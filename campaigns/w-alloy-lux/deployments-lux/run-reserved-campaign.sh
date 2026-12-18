#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"
: "${CAMPAIGN_ID:?}"
# Every job goes to the normal batch queue; sbatch would otherwise inherit a reservation from the caller.
unset SBATCH_RESERVATION
campaign="${repo}/campaigns/w-alloy-lux/campaign.yaml"
pin="$(sed -n 's/^  commit: *\([0-9a-f]\{40\}\).*/\1/p' "${campaign}")"
engine="$(dirname "${repo}")/matsim-agents-pin-${pin:0:8}"
[[ "$(git -C "${engine}" rev-parse HEAD)" == "${pin}" ]]
py="$(dirname "${repo}")/matsim-agents/.venv/bin/python"
root="$(dirname "${repo}")/runs/${CAMPAIGN_ID}"
[[ ! -e "${root}/STOP" ]] || { echo "Campaign is stopped: ${root}/STOP" >&2; exit 0; }
[[ -z "$(git -C "${repo}" status --porcelain)" ]] || {
  echo "BLOCKED: commit and publish the campaign checkout before starting the driver" >&2
  exit 2
}
head="$(git -C "${repo}" rev-parse HEAD)"
remote_head="$(git -C "${repo}" ls-remote origin refs/heads/w-alloy-lux-dft-off-spectra-fix | cut -f1)"
[[ "${head}" == "${remote_head}" ]] || { echo "BLOCKED: checkout does not match the published PR head" >&2; exit 2; }
mkdir -p "${root}/agents" "${root}/logs"
exec 9>"${root}/agents/driver.lock"
flock -n 9 || exit 0
export MATSIM_AGENTS_REPO="${engine}" MATSIM_PY="${py}" ACCOUNT=lrn130
export XALT_EXECUTABLE_TRACKING=no PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
# r4: auto-repair reset active learning in all 20 branches three times over a submit-limit wait.
export SUPERVISOR_REPAIR="${SUPERVISOR_REPAIR:-0}"
export LD_LIBRARY_PATH="/sw/lux/gcc/14.4.0/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONPATH="${repo}/tools:${engine}/src"
source "${engine}/deployments/common/hydragnn-env.sh"
hydragnn_export_pythonpath
export AI4S_PYTHON="$(dirname "${repo}")/ci-venv/bin/python"
export CAMPAIGN_ROOT="${root}" SLURM_JOB_PREFIX="walloy-${CAMPAIGN_ID}"
cd "${repo}"
"${py}" -c 'import torch, torch_scatter, hydragnn; from torch_scatter import scatter; assert scatter(torch.tensor([1.,2.]),torch.tensor([0,0])).item()==3.; print("Torch/PyG runtime passed")'
if ! "${py}" -m campaign_agents.env_guard record --root "${root}" --repo "${repo}" --engine "${engine}" --run-id "driver-$$" --python "${py}"; then
  printf '%s\n' "Environment validation failed; inspect logs before restarting" > "${root}/STOP"
  exit 3
fi
while [[ ! -e "${root}/STOP" ]]; do
  date -u +%FT%TZ > "${root}/agents/driver.heartbeat"
  "${py}" -m campaign_agents hypotheses "${campaign}" --output-dir "${root}"
  verdict="$("${py}" -m campaign_agents hypotheses-status "${campaign}" --output-dir "${root}")"
  printf '%s %s\n' "$(date -u +%FT%TZ)" "${verdict}"
  [[ "${verdict}" != complete* && "${verdict}" != halted* ]] || exit 0
  sleep "${DRIVER_INTERVAL_S:-15}"
done