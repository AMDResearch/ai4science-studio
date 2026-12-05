#!/usr/bin/env bash
# Stage ood_committee: out-of-distribution flags from the disagreement of several model variants on a
# trajectory (engine scripts/diagnostics/mlip_committee.py). Frames above the tolerances were not
# covered by the training data and must not be trusted. Exits 1 when any frame is flagged.
# Inputs (no defaults, so the tolerances are chosen on purpose, from the spread on held-out frames):
#   COMMITTEE_MEMBERS  space-separated mlip config YAMLs (>= 2 variants, e.g. seeds or fine-tunes)
#   COMMITTEE_FRAMES   trajectory file (extxyz) from a cascade, SRO or NEB run
#   COMMITTEE_ENERGY_TOL (eV/atom), COMMITTEE_FORCE_TOL (eV/A)
# Default: print the command. RUN=1 evaluates.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
require_qualified_model
S=scripts/diagnostics/mlip_committee.py
[[ -f "${S}" ]] || { echo "engine checkout has no ${S}; the pin must include it" >&2; exit 3; }
: "${COMMITTEE_MEMBERS:?set COMMITTEE_MEMBERS}" "${COMMITTEE_FRAMES:?set COMMITTEE_FRAMES}" \
  "${COMMITTEE_ENERGY_TOL:?set COMMITTEE_ENERGY_TOL}" "${COMMITTEE_FORCE_TOL:?set COMMITTEE_FORCE_TOL}"
DEST="${OUTPUT_DIR}/ood-committee"; mkdir -p "${DEST}" "${OUTPUT_DIR}/logs"
cmd=("${MATSIM_PY}" "${S}" --members ${COMMITTEE_MEMBERS} --frames "${COMMITTEE_FRAMES}" --stride "${COMMITTEE_STRIDE:-10}"
  --energy-tol "${COMMITTEE_ENERGY_TOL}" --force-tol "${COMMITTEE_FORCE_TOL}" --out "${DEST}/committee.json")
if [[ "${RUN:-0}" != 1 ]]; then echo "plan (RUN=1 to execute):"; printf '  %q' "${cmd[@]}"; echo; exit 0; fi
"${cmd[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/ood-committee.log"
