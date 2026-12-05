#!/usr/bin/env bash
# Stage dft_validation (DFT-gated): the small QE checks that fix the one DFT protocol and give the
# model qualification its missing reference data. Prepare-only: it builds the inputs and prints the
# QE commands; labelling stays manual (near_equilibrium_qe.py label / qe_protocol_check.py *-run).
#   1. cutoff: stress and Cij of 2-atom cells at 80/960 vs 100/1200 Ry   (qe_protocol_check.py cutoff-*)
#   2. magnetism: Cr AFM vs NM energy and moment                         (qe_protocol_check.py magnetism-*)
#   3. validation sets: mixing, defects, close-range collisions          (validation_sets.py build/compare)
# These are validation data, never training data. Needs resources.dft.enabled (campaign.yaml).
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
for f in scripts/datasets/validation_sets.py scripts/datasets/qe_protocol_check.py; do
  [[ -f "${f}" ]] || { echo "engine checkout has no ${f}; the pin must include the validation tools" >&2; exit 3; }
done
DEST="${OUTPUT_DIR}/dft-validation"
mkdir -p "${DEST}" "${OUTPUT_DIR}/logs"
A_W="${LATTICE_A:-3.184}"
for el_a in ${CUTOFF_CRYSTALS:-W:3.184 Ta:3.319}; do
  "${MATSIM_PY}" scripts/datasets/qe_protocol_check.py cutoff-build --element "${el_a%%:*}" --a "${el_a##*:}" --out "${DEST}/cutoff-${el_a%%:*}"
done
"${MATSIM_PY}" scripts/datasets/validation_sets.py build --a "${A_W}" --families mixing defects collisions --out "${DEST}/sets" \
  2>&1 | tee "${OUTPUT_DIR}/logs/validation-sets-build.log"
cat <<MSG
Prepared in ${DEST}. Next, by hand and after approval (QE on Lux, a few node-hours in total):
  label each cutoff-* and sets/ directory with scripts/datasets/near_equilibrium_qe.py label (see the engine docs/mlip-qualification-gate.md)
  qe_protocol_check.py cutoff-compare / magnetism-run + magnetism-report   -> fix the cutoff and the Cr treatment
  validation_sets.py compare --mlip-config ${OUTPUT_DIR}/mlip-qualification/mlip-eval.yaml   -> MLIP error on mixing/defects/collisions
MSG
