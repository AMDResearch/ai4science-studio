#!/usr/bin/env bash
# Shared helpers for the no-compute regression net (tools/regress/*). Source me; do not execute.
# Contract: every golden check renders text into a scratch dir, then either diffs it against the committed golden
# directory or (with --update) overwrites the golden. "The diff of the golden files IS the review."
#
# Variables set by regress_parse_args:
#   REGRESS_ROOT    repo tree to test (default: the tree this script lives in; pin_bump_check.sh passes a modified copy)
#   GOLDEN_DIR      golden directory to compare with (default: <this tree>/tests/golden/<kind>)
#   UPDATE          1 with --update
#   SCRATCH         scratch dir for rendered text (removed on exit)

REGRESS_LIB_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REGRESS_HOME_TREE="$(CDPATH= cd -P -- "${REGRESS_LIB_DIR}/../.." && pwd -P)"

regress_parse_args() {  # usage: regress_parse_args <kind> "$@"
  local kind="$1"; shift
  REGRESS_ROOT="${REGRESS_HOME_TREE}"; GOLDEN_DIR="${REGRESS_HOME_TREE}/tests/golden/${kind}"; UPDATE=0
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --update) UPDATE=1; shift ;;
      --root) REGRESS_ROOT="$(CDPATH= cd -P -- "${2:?--root needs a dir}" && pwd -P)"; shift 2 ;;
      --golden-dir) GOLDEN_DIR="${2:?--golden-dir needs a dir}"; shift 2 ;;
      -h|--help) echo "usage: $0 [--update] [--root TREE] [--golden-dir DIR]"; exit 0 ;;
      *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
  done
  SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/regress-${kind}.XXXXXX")"
  trap 'rm -rf "${SCRATCH}"' EXIT
  # Python for the validator: this tree's .venv if present, else the home tree's, else python3.
  if [ -z "${AI4S_PYTHON:-}" ]; then
    if [ -x "${REGRESS_ROOT}/.venv/bin/python" ]; then AI4S_PYTHON="${REGRESS_ROOT}/.venv/bin/python"
    elif [ -x "${REGRESS_HOME_TREE}/.venv/bin/python" ]; then AI4S_PYTHON="${REGRESS_HOME_TREE}/.venv/bin/python"
    else AI4S_PYTHON="python3"; fi
  fi
  export AI4S_PYTHON
}

# Replace machine-specific absolute paths by placeholders so goldens are portable between checkouts and users.
regress_normalise() {  # reads stdin, writes stdout. Env: REGRESS_ROOT, FAKE_HOME, FAKE_ENGINE, SCRATCH
  sed -e "s#${REGRESS_ROOT}#<REPO>#g" \
      -e "s#${REGRESS_HOME_TREE}#<REPO>#g" \
      -e "s#${FAKE_ENGINE:-/nonexistent-engine}#<ENGINE>#g" \
      -e "s#${FAKE_HOME:-/nonexistent-home}#<HOME>#g" \
      -e "s#${SCRATCH}#<SCRATCH>#g" \
      -e 's#/tmp/matsim-py\.[A-Za-z0-9]*#<TMP>/matsim-py.XXXXXX#g' \
      -e 's#/tmp/tmp\.[A-Za-z0-9]*#<TMP>/tmp.XXXXXXXXXX#g'
}

# Compare SCRATCH/out against GOLDEN_DIR (or copy it there with --update). Returns 0 if identical.
regress_finish() {  # usage: regress_finish <label>
  local label="$1" rc=0
  if [ "${UPDATE}" = "1" ]; then
    mkdir -p "${GOLDEN_DIR}"
    rm -rf "${GOLDEN_DIR:?}"/*
    cp -a "${SCRATCH}/out/." "${GOLDEN_DIR}/"
    echo "${label}: golden updated in ${GOLDEN_DIR} ($(find "${GOLDEN_DIR}" -type f | wc -l) files)"
    return 0
  fi
  [ -d "${GOLDEN_DIR}" ] || { echo "${label}: FAIL no golden directory ${GOLDEN_DIR} (run with --update once)" >&2; return 1; }
  if diff -ru "${GOLDEN_DIR}" "${SCRATCH}/out" > "${SCRATCH}/diff.txt"; then
    echo "${label}: OK ($(find "${GOLDEN_DIR}" -type f | wc -l) files match)"
  else
    echo "${label}: FAIL golden differs (diff is the review; accept with --update):" >&2
    sed -e "s#${SCRATCH}/out#<new>#g" "${SCRATCH}/diff.txt" | head -${REGRESS_DIFF_LINES:-80} >&2
    rc=1
  fi
  return "${rc}"
}
