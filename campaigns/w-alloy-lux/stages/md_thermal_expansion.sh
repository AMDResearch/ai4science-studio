#!/usr/bin/env bash
# Stage md_thermal_expansion: NPT thermal expansion of the qualified model against its own QHA alpha_L
# (engine scripts/diagnostics/md_thermal_expansion.py). The QHA of host_properties has no anharmonic terms;
# this shows how far the model's classical expansion departs from it above the Debye temperature.
# Default: print the command. RUN=1 evaluates (GPU or CPU, long). QHA_ALPHA (1e-6/K, same T range) is optional.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
require_qualified_model
S=scripts/diagnostics/md_thermal_expansion.py
[[ -f "${S}" ]] || { echo "engine checkout has no ${S}; the pin must include it" >&2; exit 3; }
DEST="${OUTPUT_DIR}/md-thermal-expansion"; mkdir -p "${DEST}" "${OUTPUT_DIR}/logs"
qha=(); [[ -n "${QHA_ALPHA:-}" ]] && qha=(--qha-alpha "${QHA_ALPHA}")
cmd=("${MATSIM_PY}" "${S}" --mlip-config "${OUTPUT_DIR}/mlip-qualification/mlip-eval.yaml" --element "${ELEMENT:-W}" --lattice bcc
  --a "${LATTICE_A:-3.184}" --temperatures ${MD_TEMPERATURES:-500 700 900 1100} "${qha[@]}" --out "${DEST}/md-${ELEMENT:-W}.json")
if [[ "${RUN:-0}" != 1 ]]; then echo "plan (RUN=1 to execute):"; printf '  %q' "${cmd[@]}"; echo; exit 0; fi
"${cmd[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/md-thermal-expansion.log"
