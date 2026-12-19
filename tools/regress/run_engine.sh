#!/usr/bin/env bash
# `make regress-engine`: checks that need a matsim-agents checkout (S5 input goldens, S9a consumer contract test).
# Skips with a clear message when MATSIM_AGENTS_REPO / MATSIM_PY / the Lustre pseudo dir are absent (exit 0), so CI without
# matsim-agents stays green. Login CPU only, ~35 s.
#   MATSIM_AGENTS_REPO=/path/to/matsim-agents-at-the-pin MATSIM_PY=/path/to/venv/bin/python make regress-engine
set -uo pipefail
HERE="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(CDPATH= cd -P -- "${HERE}/../.." && pwd -P)"
if [ -z "${MATSIM_AGENTS_REPO:-}" ] || [ -z "${MATSIM_PY:-}" ]; then
  echo "regress-engine: SKIP (set MATSIM_AGENTS_REPO to a matsim-agents checkout at the campaign pin and MATSIM_PY to a python with its deps)"
  exit 0
fi
fail=0
"${HERE}/walloy_inputs_golden.sh" "$@" || fail=1
PY="${AI4S_PYTHON:-${ROOT}/.venv/bin/python}"; [ -x "${PY}" ] || PY=python3
(cd "${ROOT}" && PYTHONDONTWRITEBYTECODE=1 "${PY}" -m unittest tests.test_engine_contract 2>&1 | tail -n 4) || fail=1
[ "${fail}" -eq 0 ] && echo "REGRESS-ENGINE: done" || echo "REGRESS-ENGINE: FAILED" >&2
exit "${fail}"
