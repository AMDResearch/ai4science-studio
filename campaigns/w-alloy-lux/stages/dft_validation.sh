#!/usr/bin/env bash
# Stage dft_validation (DFT-gated): small QE checks that give the model qualification its missing
# reference data. Prepare-only: it builds the inputs and prints the QE commands; labelling stays
# manual (near_equilibrium_qe.py label / qe_protocol_check.py magnetism-*).
#   1. magnetism: Cr AFM vs NM energy and moment                         (qe_protocol_check.py magnetism-*)
#   2. validation sets: mixing, defects, close-range collisions          (validation_sets.py build/compare)
# The cutoff is not checked here: 180/2160 Ry is the owner's decision of 2026-12-05 for every campaign
# calculation (the engine campaign file at the pin plus the prepare overlay). The former 80/960 vs 100/1200 Ry cutoff check
# (qe_protocol_check.py cutoff-*) compared two retired settings and was removed.
# Label with a QE config at 180/2160 Ry and the sets' k-spacing (0.22 1/A, 2pi included). The
# campaign's fixed meshes (54-atom 6x6x6, 1,024-atom 3x3x3) apply to cells of those sizes.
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
if [[ -n "${MAGNETIC_CALIBRATION_PLAN:-}" ]]; then
  "${MATSIM_PY}" "${STAGE_DIR}/magnetic_calibration.py" prepare \
    --plan "${MAGNETIC_CALIBRATION_PLAN}" --pseudo-dir "${PSEUDO_DIR:?set PSEUDO_DIR}" \
    --out "${DEST}/magnetic-calibration"
fi
A_W="${LATTICE_A:-3.184}"
"${MATSIM_PY}" scripts/datasets/validation_sets.py build --a "${A_W}" --families mixing defects collisions --out "${DEST}/sets" \
  2>&1 | tee "${OUTPUT_DIR}/logs/validation-sets-build.log"
cat <<MSG
Prepared in ${DEST}. Next, by hand and after approval (QE on Lux, a few node-hours in total):
  label sets/ with scripts/datasets/near_equilibrium_qe.py label at 180/2160 Ry (see the engine docs/mlip-qualification-gate.md);
    give its --qe-config the campaign checkpoint block (QE checkpoint/restart, engine #143/#148, 1 h segments):
$(sed -n '/^checkpoint:/,$p' "${STAGE_DIR}/../config/qe-checkpoint-lux.yaml" | sed 's/^/      /')
  qe_protocol_check.py magnetism-run + magnetism-report   -> the Cr treatment
  validation_sets.py compare --mlip-config ${OUTPUT_DIR}/mlip-qualification/mlip-eval.yaml   -> MLIP error on mixing/defects/collisions
MSG
