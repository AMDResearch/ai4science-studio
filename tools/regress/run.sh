#!/usr/bin/env bash
# `make regress`: the no-compute, no-matsim-agents regression net (seconds). Runs every golden check, reports all, exits 1 if any
# fails. Extra checks are appended here by later steps. Pass --update to rewrite the goldens (review the git diff!).
set -uo pipefail
HERE="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
fail=0
for check in shell_syntax boundary_check pin_check golden_launch golden_wrappers pwout_verdict; do
  if [ "${check}" = shell_syntax ] || [ "${check}" = boundary_check ]; then args=(); else args=("$@"); fi
  "${HERE}/${check}.sh" "${args[@]}" || fail=1
done
[ "${fail}" -eq 0 ] && echo "REGRESS: all checks passed" || echo "REGRESS: FAILED" >&2
exit "${fail}"
