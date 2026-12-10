#!/usr/bin/env bash
# Keep exactly one hypothesis driver alive on the Lux login nodes.
#   CAMPAIGN_ID=<id> driver-watchdog.sh install   add the cron entry (every 10 min) on this login node
#   CAMPAIGN_ID=<id> driver-watchdog.sh remove    remove it
#   CAMPAIGN_ID=<id> driver-watchdog.sh env-status          baseline vs current Python environment, upgrade history
#   CAMPAIGN_ID=<id> driver-watchdog.sh accept-env --note "why"   upgrade: the current venv becomes the baseline
#   CAMPAIGN_ID=<id> driver-watchdog.sh           (cron) start the driver in tmux if no driver holds the campaign lock and STOP is absent
# The driver's flock (RUN_ROOT/agents/driver.lock) makes a copy started on another login node exit at once, so the
# entry can be installed on several login nodes for failover. Rotates the driver log above 50 MB.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "${here}/../../.." && pwd -P)"
campaign_id="${CAMPAIGN_ID:?set CAMPAIGN_ID (e.g. walloy-20261209)}"
root="${DRIVER_ROOT:-$(dirname "${repo}")/runs/${campaign_id}}"
log="${root}/logs/hypotheses-driver-login.out"
tag="# walloy-driver-watchdog ${root}"
case "${1:-run}" in
  install)
    ( crontab -l 2>/dev/null | { grep -vF "${tag}" || true; }; mkdir -p "${root}/logs"; echo "*/10 * * * * CAMPAIGN_ID=${campaign_id} ${here}/driver-watchdog.sh >> ${root}/logs/driver-watchdog.log 2>&1 ${tag}" ) | crontab -
    echo "installed on $(hostname -s): $(crontab -l | grep -F "${tag}")"; exit 0 ;;
  remove)
    { crontab -l 2>/dev/null | { grep -vF "${tag}" || true; }; } | crontab -; echo "removed on $(hostname -s)"; exit 0 ;;
  accept-env|env-status)
    campaign="${repo}/campaigns/w-alloy-lux/campaign.yaml"
    pin="$(sed -n 's/^  commit: *\([0-9a-f]\{40\}\).*/\1/p' "${campaign}" | head -1)"
    engine="${DRIVER_ENGINE:-$(dirname "${repo}")/matsim-agents-pin-${pin:0:8}}"
    py="${MATSIM_PY:-${engine}/.venv/bin/python}"
    [[ -x "${py}" ]] || py="$(dirname "${repo}")/matsim-agents/.venv/bin/python"
    if [[ "$1" == accept-env ]]; then action=(accept --by "$(id -un)@$(hostname -s)"); else action=(status); fi
    shift
    PYTHONPATH="${repo}/tools" exec "${py}" -m campaign_agents.env_guard "${action[@]}" --root "${root}" --python "${py}" "$@" ;;
esac
[[ -e "${root}/STOP" ]] && exit 0
mkdir -p "${root}/logs" "${root}/agents"
exec 8> "${root}/agents/driver.lock"
if ! flock -n 8; then
  exit 0  # a driver (here or on another login node) holds the campaign
fi
flock -u 8; exec 8>&-
if [[ -f "${log}" ]] && (( $(stat -c %s "${log}") > 52428800 )); then
  mv "${log}" "${log}.$(date -u +%Y%m%dT%H%M%S)"; ls -1t "${log}".* 2>/dev/null | tail -n +6 | xargs -r rm -f
fi
tmux="$(command -v tmux || echo /sw/lux/spack/envs/env_1/opt/gcc-11.5.0/tmux-3.6a-bhkl4ujbs5xg7mmgmqt42wtjacbtv7gs/bin/tmux)"
# One tmux session per campaign, matched exactly: restarting one driver must not kill another campaign's.
session="walloy-driver-${campaign_id}"
"${tmux}" kill-session -t "=${session}" 2>/dev/null || true
"${tmux}" new -d -s "${session}" "cd ${repo} && env -u MATSIM_AGENTS_REPO CAMPAIGN_ID=${campaign_id} ${here}/run-hypotheses-driver.sh >> ${log} 2>&1"
echo "$(date -u +%FT%TZ) $(hostname -s): driver (re)started"
if [[ -f "${root}/agents/driver.heartbeat" ]]; then
  to="${DRIVER_MAIL_TO:-$(git -C "${repo}" config user.email 2>/dev/null)}"
  [[ -z "${to}" ]] || printf 'Subject: [%s] driver restarted on %s\n\nlast heartbeat %s\n' "$(basename "${root}")" \
    "$(hostname -s)" "$(cat "${root}/agents/driver.heartbeat")" | /usr/sbin/sendmail -t "${to}" 2>/dev/null || true
fi
