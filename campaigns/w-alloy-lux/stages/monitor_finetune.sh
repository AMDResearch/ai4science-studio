#!/usr/bin/env bash
set -uo pipefail
for variant in ${FT_VARIANTS:-}; do
  [[ "${variant##*:}" == 2 ]] || { echo "FAIL: only magnetic moment-head training is supported" >&2; exit 5; }
done
unset FT_CONTROL_INIT
export WALLOY_REAL_PY="${MATSIM_PY:-${MATSIM_AGENTS_REPO:?}/.venv/bin/python}"
export WALLOY_RECIPE_INIT="${FT_INIT:-}"
export MATSIM_PY="$(dirname "${BASH_SOURCE[0]}")/recipe_python.sh"
# Same epoch ceiling and early stopping as the walloy-20261217-clean campaign.
# 3e-5 raised train and validation loss from epoch 1 in every r4 branch.
export FT_EPOCHS=150 FT_LR=1e-5 FT_BATCH="${FT_BATCH:-8}"
export FT_SEED="${FT_SEED:-1}" FT_EARLY_STOPPING_PATIENCE=12
job="${MATSIM_AGENTS_REPO:?}/deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh"
out="${FT_OUT:?}"
mkdir -p "${out}/performance"
started="$(date +%s)"
log="${out}/performance/gpu-${SLURM_JOB_ID:-local}-${SLURM_RESTART_COUNT:-0}.log"
python3 "${MATSIM_AGENTS_REPO}/deployments/common/qe_gpu_telemetry.py" sample \
  --platform lux --output "${log}" &
sampler=$!
child=0
forward_signal() { (( child == 0 )) || kill -USR1 "${child}" 2>/dev/null || true; }
trap forward_signal USR1
rc=0
bash "${job}" &
child=$!
while :; do
  rc=0
  wait "${child}" || rc=$?
  (( rc == 0 )) && break
  if (( rc > 128 )) && kill -0 "${child}" 2>/dev/null; then continue; fi
  break
done
kill -TERM "${sampler}" 2>/dev/null || true
wait "${sampler}" || true
printf '%s %s %s %s\n' "${started}" "$(date +%s)" "${rc}" "${log}" > "${log%.log}.timing"
exit "${rc}"