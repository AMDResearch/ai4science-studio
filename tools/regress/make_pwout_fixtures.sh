#!/usr/bin/env bash
# Regenerate tests/golden-inputs for S6 (tests/fixtures/pwout/) from REAL pw.out files of the 2026-12-04 W-alloy runs.
# Needs read access to the Lustre run directory; the committed fixtures are excerpts only (head + tail + the lines the
# success verdict greps for), never the whole 0.8 MB files. Run by hand when a new real failure mode is worth pinning:
#   RUN_DIR=/lustre/orion/csc709/scratch/ashwinaji/walloy-run-2026-12-04 tools/regress/make_pwout_fixtures.sh
set -euo pipefail
RUN_DIR="${RUN_DIR:-/lustre/orion/csc709/scratch/ashwinaji/walloy-run-2026-12-04}"
OUT="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)/tests/fixtures/pwout"
[ -d "${RUN_DIR}" ] || { echo "RUN_DIR not readable: ${RUN_DIR}" >&2; exit 2; }
mkdir -p "${OUT}/ok" "${OUT}/fail"
excerpt() {  # excerpt <src> <dst>
  local src="$1" dst="$2"
  if [ ! -r "${src}" ]; then echo "UNREADABLE (skipped): ${src}" >&2; return 0; fi
  local n; n="$(wc -l < "${src}")"
  {
    echo "[fixture: excerpt of a real pw.out, ${n} lines; source ${src#"${RUN_DIR}"/} under ${RUN_DIR##*/}]"
    head -n 25 "${src}"
    echo "[... elided ...]"
    # the lines the verdict looks at, each with 1 line of context (only in the converged files these exist)
    grep -n -B1 -A1 -E 'convergence has been achieved|^!|convergence NOT achieved|Error in routine|%%%%%%%%%%' "${src}" | tail -n 12 | sed -E 's/^[0-9]+[:-]//' || true
    echo "[... elided ...]"
    tail -n 30 "${src}"
  } > "${dst}"
}
declare -A OK=( [kconv-k4]=kconv-lux/k4 [kconv-k6]=kconv-lux/k6 [kconv-k8]=kconv-lux/k8
  [cutoff-k4-e080_960]=cutoff-k4/e080_960/k4 [cutoff-k4-e120_1440]=cutoff-k4/e120_1440/k4
  [cutoff-k4-e140_1680]=cutoff-k4/e140_1680/k4 [cutoff-k4-e160_1920]=cutoff-k4/e160_1920/k4
  [omp8-k4]=omp-test/omp8/k4 [omp16-k4]=omp-test/omp16/k4 )
for k in "${!OK[@]}"; do excerpt "${RUN_DIR}/${OK[$k]}/pw.out" "${OUT}/ok/${k}.pw.out"; done
for j in 459460 459464 459468 459512 459521; do excerpt "${RUN_DIR}/failed-${j}/pw.out" "${OUT}/fail/failed-${j}.pw.out"; done
echo "fixtures written to ${OUT}"
