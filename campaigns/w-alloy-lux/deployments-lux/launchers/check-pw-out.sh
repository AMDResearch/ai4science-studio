#!/bin/bash
# Report whether each given pw.x output is a real success on Lux.
# usage: check-pw-out.sh pw.out [pw.out ...]    (exit 0 only if ALL are successes)
# Reads each whole file; the exit code of pw.x is irrelevant (the old Lux debug Open MPI exited 134; the new stack exits 0).
set -uo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../setup/lux-qe-env.sh"
rc=0
for f in "$@"; do
  if lux_pw_ok "${f}"; then
    e=$(grep '^!' "${f}" | tail -n 1)
    echo "OK    ${f}  ${e}"
  else
    echo "FAIL  ${f}  (need 'convergence has been achieved' AND 'JOB DONE', no error marker)" >&2
    rc=1
  fi
done
exit "${rc}"
