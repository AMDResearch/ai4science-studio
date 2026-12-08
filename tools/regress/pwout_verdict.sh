#!/usr/bin/env bash
# S6: golden verdicts of check-pw-out.sh (lux_pw_ok) over pw.out fixtures: real excerpts (tests/fixtures/pwout/ok = expected
# PASS, fail = expected FAIL: UCX ibv_reg_mr, OOM, hang jobs 459460/459464/459468/459512/459521) and hand-made synthetic cases.
# `ok/` fixtures must PASS and `fail/` + `synthetic/` must FAIL EXCEPT where the golden says otherwise; the golden is the
# arbiter, but this script additionally refuses an `ok/` fixture that does not pass (a verdict regression on a real run).
set -euo pipefail
# shellcheck source=tools/regress/_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
regress_parse_args pwout "$@"
CHECK="${REGRESS_ROOT}/campaigns/w-alloy-lux/deployments-lux/launchers/check-pw-out.sh"
FIX="${REGRESS_ROOT}/tests/fixtures/pwout"
[ -d "${FIX}" ] || FIX="${REGRESS_HOME_TREE}/tests/fixtures/pwout"
FIX_OC="${REGRESS_ROOT}/tests/fixtures/pwout-outcome"   # X3: pw.out beside a matsim-agents outcome.json (cross-check; the grep verdict decides)
[ -d "${FIX_OC}" ] || FIX_OC="${REGRESS_HOME_TREE}/tests/fixtures/pwout-outcome"
mkdir -p "${SCRATCH}/out"
bad=0
: > "${SCRATCH}/out/verdicts.txt"
for f in $(cd "${FIX}" && find . -name '*.pw.out' | sort); do
  rc=0
  msg="$(env -i PATH=/usr/bin:/bin bash "${CHECK}" "${FIX}/${f#./}" 2>&1)" || rc=$?
  verdict=PASS; [ "${rc}" -eq 0 ] || verdict=FAIL
  line="$(printf '%s %s rc=%s | %s' "${verdict}" "${f#./}" "${rc}" "$(printf '%s' "${msg}" | head -n 1 | sed -e "s#${FIX}/##" | cut -c1-160)")"
  echo "${line}" >> "${SCRATCH}/out/verdicts.txt"
  case "${f}" in ./ok/*) [ "${verdict}" = PASS ] || { echo "S6: real converged run no longer passes: ${f}" >&2; bad=1; } ;;
                 ./fail/*) [ "${verdict}" = FAIL ] || { echo "S6: real failed run now passes: ${f}" >&2; bad=1; } ;; esac
done
# Fixtures with outcome.json: the verdict is still the grep one; a disagreeing outcome.json adds a LUX-VERDICT-MISMATCH line (first line below).
if [ -d "${FIX_OC}" ]; then
  for d in $(cd "${FIX_OC}" && find . -name pw.out | sort); do
    rc=0
    msg="$(env -i PATH=/usr/bin:/bin bash "${CHECK}" "${FIX_OC}/${d#./}" 2>&1)" || rc=$?
    verdict=PASS; [ "${rc}" -eq 0 ] || verdict=FAIL
    printf '%s %s rc=%s | %s\n' "${verdict}" "outcome/${d#./}" "${rc}" "$(printf '%s' "${msg}" | head -n 1 | sed -e "s#${FIX_OC}/##" -e "s#${REGRESS_ROOT}#<root>#g" | cut -c1-200)" >> "${SCRATCH}/out/verdicts.txt"
  done
fi
regress_finish "S6 pwout_verdict ($(wc -l < "${SCRATCH}/out/verdicts.txt") fixtures)" || bad=1
exit "${bad}"
