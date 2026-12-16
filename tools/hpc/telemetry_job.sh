#!/usr/bin/env bash
# telemetry_job.sh CMD...: run CMD between tools/hpc/telemetry.sh start and stop, for stage jobs that make no telemetry calls of their own.
set -uo pipefail
source "${AI4S_REPO_ROOT:?set AI4S_REPO_ROOT to the Studio checkout}/tools/hpc/telemetry.sh"
# A job submitted from a shell without Lmod (cron, non-login ssh) has no module command or default modules, which Omnistat needs.
if ! type module >/dev/null 2>&1; then set +u; source "${AI4S_SHELL_PROFILE:-/etc/profile}" >/dev/null 2>&1 || true; set -u; fi
ai4s_telemetry_start "${AI4S_STAGE_ID:-unknown}"
child=0
forward_signal() { (( child == 0 )) || kill -USR1 "${child}" 2>/dev/null || true; }
trap forward_signal USR1
"$@" &
child=$!
rc=0
while :; do
  rc=0
  wait "${child}" || rc=$?
  # A trapped signal interrupts wait while the job still runs: keep waiting.
  if (( rc > 128 )) && kill -0 "${child}" 2>/dev/null; then continue; fi
  break
done
ai4s_telemetry_stop
exit "${rc}"
