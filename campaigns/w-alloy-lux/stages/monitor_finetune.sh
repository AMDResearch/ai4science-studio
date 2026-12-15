#!/usr/bin/env bash
set -uo pipefail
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