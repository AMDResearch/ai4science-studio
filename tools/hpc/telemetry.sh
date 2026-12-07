#!/usr/bin/env bash
# Per-job telemetry helper (sourced; functions only; research/engineering use only).
#
#   source tools/hpc/telemetry.sh
#   ai4s_telemetry_start [stage_id]        once per Slurm job, after the environment is set up
#   ai4s_telemetry_mark <step> start|end [key=value ...]   step markers (a file append on the batch host)
#   ai4s_telemetry_heartbeat [state]       one heartbeat line now (the start function also runs a background loop)
#   ai4s_telemetry_stop                    idempotent; also installed as an EXIT trap when the caller has none
#
# Gate: AI4S_TELEMETRY = none (default, also unset or any other value) | omnistat. With telemetry off EVERY function is a no-op that
# writes nothing. Telemetry must never change a result or fail a stage: every function returns 0, never uses `set`, and a collector
# problem is recorded as a reason string in the start event (source "none" + reason) and the job carries on.
#
# Env (all optional):
#   AI4S_TELEMETRY_INTERVAL     Omnistat sampling interval in seconds (default 10; invalid values fall back to 10)
#   AI4S_TELEMETRY_ROOT         parent of the per-job dirs (default <AI4S_RUN_DIR|KCONV_DIR|PWD>/telemetry; keep it on Lustre)
#   AI4S_TELEMETRY_HEARTBEAT_S  heartbeat period in seconds (default 45; 0 = no background heartbeat)
#   AI4S_STAGE_ID               stage id recorded in every event (the start argument is the fallback, then "unknown")
#   OMNISTAT_MODULE / OMNISTAT_PYTHON_MODULE / OMNISTAT_MODULEPATH   Lmod names (defaults below = sites/lux.yaml telemetry.omnistat)
#   AI4S_TELEMETRY_PORT         port of the usermode VictoriaMetrics for queries (default 9090: what the Lux omnistat config binds)
# Output, all under <root>/<slurm_jobid>/ (Lustre): events.jsonl (start/mark/end events), heartbeat.jsonl, omnistat.config (rendered
# from the site config, which is never edited), omnistat-db/, modload.log, start.log, stop.log, rms_jobinfo.
# Probe findings applied (2026-12-07, jobs 466745-466747): never pipe `module load` (a pipe runs it in a subshell and the environment
# change is lost) so output goes to a file; python/3.14.5 must be loaded with omnistat/1.16.0 and $OMNISTAT_CONFIG checked afterwards;
# the usermode VictoriaMetrics listens on :9090; NIC byte counters are cumulative (consumers use rate() or start/end differences).
# The Omnistat environment (python 3.14, ROCm 7.14 SMI) lives only in subshells: the caller's PATH/LD_LIBRARY_PATH are never changed.

# Defaults as one record, compared with sites/lux.yaml `telemetry` by tools/ai4s_validate/tests/test_telemetry_helper.py.
ai4s_telemetry_defaults() {
  printf 'python_module\t%s\n' "${OMNISTAT_PYTHON_MODULE:-python/3.14.5}"
  printf 'omnistat_module\t%s\n' "${OMNISTAT_MODULE:-omnistat/1.16.0}"
  printf 'modulepath\t%s\n' "${OMNISTAT_MODULEPATH:-/ccs/sw/lux/amdsw/modulefiles}"
  printf 'interval_s\t%s\n' "10"
  printf 'port\t%s\n' "${AI4S_TELEMETRY_PORT:-9090}"
  printf 'heartbeat_every_s\t%s\n' "${AI4S_TELEMETRY_HEARTBEAT_S:-45}"
  return 0
}

_ai4s_tel_on() { [ "${AI4S_TELEMETRY:-none}" = "omnistat" ]; }
_ai4s_tel_now() { date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || echo unknown; }
_ai4s_tel_esc() { local s="${1-}"; s="${s//\\/\\\\}"; s="${s//\"/\\\"}"; s="${s//$'\n'/ }"; s="${s//$'\t'/ }"; printf '%s' "${s}"; }
_ai4s_tel_hosts_json() {
  local list h out="" first=1
  list="$(scontrol show hostnames "${SLURM_JOB_NODELIST:-}" 2>/dev/null)"
  [ -n "${list}" ] || list="$(hostname 2>/dev/null)"
  for h in ${list}; do
    [ "${first}" = 1 ] || out="${out},"
    out="${out}\"$(_ai4s_tel_esc "${h}")\""; first=0
  done
  printf '[%s]' "${out}"
}
_ai4s_tel_interval() {
  local v="${AI4S_TELEMETRY_INTERVAL:-10}"
  case "${v}" in ''|*[!0-9.]*|*.*.*|.|0|0.0) v=10 ;; esac
  printf '%s' "${v}"
}
# Append one JSON line: _ai4s_tel_emit <file> <event> [extra-json-fragment-starting-with-a-comma]
_ai4s_tel_emit() {
  local file="$1" ev="$2" extra="${3:-}"
  [ -n "${AI4S_TELEMETRY_JOB_DIR:-}" ] || return 0
  printf '{"event":"%s","ts":"%s","slurm_jobid":"%s","stage_id":"%s","source":"%s"%s}\n' \
    "$(_ai4s_tel_esc "${ev}")" "$(_ai4s_tel_now)" "$(_ai4s_tel_esc "${SLURM_JOB_ID:-none}")" \
    "$(_ai4s_tel_esc "${AI4S_TELEMETRY_STAGE:-unknown}")" "${AI4S_TELEMETRY_SOURCE:-none}" "${extra}" \
    >> "${AI4S_TELEMETRY_JOB_DIR}/${file}" 2>/dev/null || true
  return 0
}

# Everything that needs Omnistat's environment runs in this subshell. Args: start|stop. Exit 0 = ok, else a reason word on fd 3.
_ai4s_tel_usermode() {
  local action="$1" dir="${AI4S_TELEMETRY_JOB_DIR}" cfg
  cfg="${dir}/omnistat.config"
  (
    type module >/dev/null 2>&1 || { echo "module command unavailable"; exit 10; }
    [ -z "${OMNISTAT_MODULEPATH:-/ccs/sw/lux/amdsw/modulefiles}" ] || module use "${OMNISTAT_MODULEPATH:-/ccs/sw/lux/amdsw/modulefiles}" >/dev/null 2>&1 || true
    # no pipe: the environment change must stay in this subshell's shell, output goes to a file
    module load "${OMNISTAT_PYTHON_MODULE:-python/3.14.5}" "${OMNISTAT_MODULE:-omnistat/1.16.0}" >> "${dir}/modload.log" 2>&1
    [ -n "${OMNISTAT_CONFIG:-}" ] || { echo "omnistat module did not set OMNISTAT_CONFIG (python dependency or module path missing)"; exit 11; }
    command -v omnistat-usermode >/dev/null 2>&1 || { echo "omnistat-usermode not on PATH after module load"; exit 12; }
    if [ "${action}" = start ]; then
      [ -r "${OMNISTAT_CONFIG}" ] || { echo "site omnistat config not readable"; exit 13; }
      # Render a per-run copy; the site config is never edited. Data and the rms detection file go to the run dir (shared FS).
      sed -e "s|^victoria_datadir *=.*|victoria_datadir = ${dir}/omnistat-db|" \
          -e "s|^job_detection_file *=.*|job_detection_file = ${dir}/rms_jobinfo|" \
          "${OMNISTAT_CONFIG}" > "${cfg}" 2>/dev/null || { echo "could not render config"; exit 14; }
      mkdir -p "${dir}/omnistat-db" 2>/dev/null || true
    fi
    [ -r "${cfg}" ] || { echo "rendered config missing"; exit 15; }
    export NO_PROXY="${NO_PROXY:+${NO_PROXY},}localhost,127.0.0.1" no_proxy="${no_proxy:+${no_proxy},}localhost,127.0.0.1"
    cd "${dir}" || exit 16
    if [ "${action}" = start ]; then
      ${AI4S_TELEMETRY_TIMEOUT_CMD-timeout 120} omnistat-usermode --configfile "${cfg}" --start --interval "$(_ai4s_tel_interval)" >> "${dir}/start.log" 2>&1 \
        || { echo "omnistat-usermode --start failed (see start.log)"; exit 17; }
    else
      ${AI4S_TELEMETRY_TIMEOUT_CMD-timeout 60} omnistat-usermode --configfile "${cfg}" --stopexporters >> "${dir}/stop.log" 2>&1
      ${AI4S_TELEMETRY_TIMEOUT_CMD-timeout 60} omnistat-usermode --configfile "${cfg}" --stopserver >> "${dir}/stop.log" 2>&1
      exit 0
    fi
  ) 2>/dev/null
}

ai4s_telemetry_start() {
  _ai4s_tel_on || return 0
  [ -z "${AI4S_TELEMETRY_STARTED:-}" ] || return 0   # once per job
  AI4S_TELEMETRY_STARTED=1
  AI4S_TELEMETRY_STAGE="${AI4S_STAGE_ID:-${1:-unknown}}"
  local root jobid reason="" t0 t1
  jobid="${SLURM_JOB_ID:-nojob}"
  root="${AI4S_TELEMETRY_ROOT:-${AI4S_RUN_DIR:-${KCONV_DIR:-${PWD}}}/telemetry}"
  AI4S_TELEMETRY_JOB_DIR="${root}/${jobid}"
  if ! mkdir -p "${AI4S_TELEMETRY_JOB_DIR}" 2>/dev/null; then AI4S_TELEMETRY_JOB_DIR=""; return 0; fi
  AI4S_TELEMETRY_SOURCE="none"
  t0="$(date +%s 2>/dev/null || echo 0)"
  reason="$(_ai4s_tel_usermode start)" && AI4S_TELEMETRY_SOURCE="omnistat"
  t1="$(date +%s 2>/dev/null || echo 0)"
  local extra
  extra=",\"hosts\":$(_ai4s_tel_hosts_json),\"interval_s\":$(_ai4s_tel_interval),\"port\":${AI4S_TELEMETRY_PORT:-9090},\"start_took_s\":$(( t1 - t0 ))"
  [ "${AI4S_TELEMETRY_SOURCE}" = omnistat ] || extra="${extra},\"reason\":\"$(_ai4s_tel_esc "${reason:-start failed}")\""
  _ai4s_tel_emit events.jsonl start "${extra}"
  ai4s_telemetry_heartbeat "${AI4S_TELEMETRY_SOURCE}-start"
  local every="${AI4S_TELEMETRY_HEARTBEAT_S:-45}"
  case "${every}" in ''|*[!0-9]*) every=45 ;; esac
  if [ "${every}" -gt 0 ] 2>/dev/null; then
    (
      trap 'kill "${s:-0}" 2>/dev/null; exit 0' TERM
      while :; do
        sleep "${every}" & s=$!
        wait "${s}"
        ai4s_telemetry_heartbeat running
      done
    ) >/dev/null 2>&1 &
    AI4S_TELEMETRY_HB_PID=$!
  fi
  # EXIT trap only when the caller has none; the trap does not change the exit status.
  [ -n "$(trap -p EXIT 2>/dev/null)" ] || trap 'ai4s_telemetry_stop' EXIT
  return 0
}

ai4s_telemetry_mark() {
  _ai4s_tel_on || return 0
  [ -n "${AI4S_TELEMETRY_JOB_DIR:-}" ] || return 0
  local step="${1:-step}" phase="${2:-mark}" extra="" kv k v
  shift 2 2>/dev/null || shift $# 2>/dev/null
  for kv in "$@"; do k="${kv%%=*}"; v="${kv#*=}"; extra="${extra},\"$(_ai4s_tel_esc "${k}")\":\"$(_ai4s_tel_esc "${v}")\""; done
  _ai4s_tel_emit events.jsonl mark ",\"step\":\"$(_ai4s_tel_esc "${step}")\",\"phase\":\"$(_ai4s_tel_esc "${phase}")\"${extra}"
  return 0
}

# One heartbeat line: state, omnistat up|down|skipped, mean GPU utilisation (null when unknown) from a single local PromQL query.
ai4s_telemetry_heartbeat() {
  _ai4s_tel_on || return 0
  [ -n "${AI4S_TELEMETRY_JOB_DIR:-}" ] || return 0
  local state="${1:-running}" om="skipped" gpu="null" port="${AI4S_TELEMETRY_PORT:-9090}" v load
  if [ "${AI4S_TELEMETRY_SOURCE:-none}" = omnistat ] && [ -z "${AI4S_TELEMETRY_STOPPED:-}" ] && command -v curl >/dev/null 2>&1; then
    if curl -s -m 2 --noproxy '*' "http://localhost:${port}/health" >/dev/null 2>&1; then
      om="up"
      v="$(curl -s -m 3 --noproxy '*' "http://localhost:${port}/api/v1/query" --data-urlencode 'query=avg(rocm_utilization_percentage)' 2>/dev/null \
           | sed -n 's/.*"value":\[[^,]*,"\([-0-9.eE+]*\)".*/\1/p')"
      [ -z "${v}" ] || gpu="${v}"
    else
      om="down"
    fi
  fi
  load="$(cut -d' ' -f1 /proc/loadavg 2>/dev/null || echo null)"
  _ai4s_tel_emit heartbeat.jsonl heartbeat ",\"state\":\"$(_ai4s_tel_esc "${state}")\",\"omnistat\":\"${om}\",\"gpu_util_mean\":${gpu},\"load1\":${load:-null}"
  return 0
}

ai4s_telemetry_stop() {
  _ai4s_tel_on || return 0
  [ -n "${AI4S_TELEMETRY_JOB_DIR:-}" ] || return 0
  [ -z "${AI4S_TELEMETRY_STOPPED:-}" ] || return 0
  AI4S_TELEMETRY_STOPPED=1
  if [ -n "${AI4S_TELEMETRY_HB_PID:-}" ]; then
    kill "${AI4S_TELEMETRY_HB_PID}" 2>/dev/null
    wait "${AI4S_TELEMETRY_HB_PID}" 2>/dev/null
    AI4S_TELEMETRY_HB_PID=""
  fi
  local t0 t1
  t0="$(date +%s 2>/dev/null || echo 0)"
  [ "${AI4S_TELEMETRY_SOURCE:-none}" != omnistat ] || _ai4s_tel_usermode stop >/dev/null
  t1="$(date +%s 2>/dev/null || echo 0)"
  _ai4s_tel_emit events.jsonl end ",\"stop_took_s\":$(( t1 - t0 ))"
  return 0
}
