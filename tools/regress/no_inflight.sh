#!/usr/bin/env bash
# S12 run-state guard: FAIL (exit 1) when `squeue -u $USER` shows campaign jobs (names walloy-* or qe-*), because job scripts
# are SOURCED AT RUN TIME (qe_kconv_job.sbatch sources deployments-lux/setup/lux-qe-env.sh when the job starts; Slurm spools only
# the sbatch file itself). Editing, moving or renaming deployments-lux/ or the matsim-agents checkout a job uses while a job is queued or
# running changes that job. Run this before every step that touches deployments-lux/, the matsim-agents checkout, or lux-qe-env.sh.
#   tools/regress/no_inflight.sh            exit 0 = nothing in flight (or squeue unavailable: SKIPPED, stated clearly)
# Env: INFLIGHT_PATTERN (extended regex on the job name, default '^(walloy-|qe-)'), USER.
set -uo pipefail
PATTERN="${INFLIGHT_PATTERN:-^(walloy-|qe-)}"
if ! command -v squeue >/dev/null 2>&1; then
  echo "no_inflight: SKIP (squeue not available on this host; cannot see in-flight jobs. Run it on a Lux login node before touching deployments-lux/)"
  exit 0
fi
out="$(squeue -u "${USER:-$(id -un)}" -h -o '%i %j %T' 2>&1)" || { echo "no_inflight: SKIP (squeue failed: ${out})"; exit 0; }
hits="$(printf '%s\n' "${out}" | awk -v pat="${PATTERN}" 'NF>=2 && $2 ~ pat {print}')"
if [ -n "${hits}" ]; then
  echo "no_inflight: FAIL campaign jobs are queued/running; do not edit deployments-lux/ or the matsim-agents checkout until they finish (or submit from an immutable worktree):" >&2
  printf '%s\n' "${hits}" | sed 's/^/  /' >&2
  exit 1
fi
echo "no_inflight: OK (no walloy-*/qe-* jobs for ${USER:-$(id -un)})"
