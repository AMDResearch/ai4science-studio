#!/usr/bin/env bash
# gpu_telemetry_job.sh CMD...: run CMD under the 1 s rocm-smi sampler (GPU use %, VRAM %, memory activity %).
# Writes PERF_DIR/gpu-<jobid>-<restart>[-<array>].log and a .timing beside it (started finished exit_code log).
set -uo pipefail
dir="${PERF_DIR:?set PERF_DIR to the performance directory of this job}"
mkdir -p "${dir}"
tag="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}-${SLURM_RESTART_COUNT:-0}${SLURM_ARRAY_TASK_ID:+-${SLURM_ARRAY_TASK_ID}}"
log="${dir}/gpu-${tag}.log"
started="$(date +%s)"
sampler=""
telemetry="${MATSIM_AGENTS_REPO:-${PROJECT_ROOT:-}}/deployments/common/qe_gpu_telemetry.py"
if [[ -f "${telemetry}" ]] && command -v rocm-smi >/dev/null; then
  python3 "${telemetry}" sample --platform lux --output "${log}" &
  sampler=$!
fi
child=0
forward_signal() { (( child == 0 )) || kill -USR1 "${child}" 2>/dev/null || true; }
trap forward_signal USR1
"$@" &
child=$!
rc=0
while :; do
  rc=0
  wait "${child}" || rc=$?
  (( rc == 0 )) && break
  # A trapped signal interrupts wait while the job still runs: keep waiting.
  if (( rc > 128 )) && kill -0 "${child}" 2>/dev/null; then continue; fi
  break
done
if [[ -n "${sampler}" ]]; then kill -TERM "${sampler}" 2>/dev/null || true; wait "${sampler}" || true; fi
printf '%s %s %s %s\n' "${started}" "$(date +%s)" "${rc}" "${log}" > "${log%.log}.timing"
exit "${rc}"
