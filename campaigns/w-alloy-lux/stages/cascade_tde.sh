#!/usr/bin/env bash
# Stage cascade_tde: threshold displacement energy E_d of the model with the cascades' short-range
# repulsion (ZBL, already set in config/cascade-mlip-lux.yaml), per direction, against a reference
# window. A model whose E_d is far from the W value (~90 eV, 80-120 eV window) must not drive cascades.
# Default: print the command. RUN=1 evaluates (needs the model record, see mlip_qualification).
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
require_qualified_model
T=scripts/cascade/threshold_displacement.py
[[ -f "${T}" ]] || { echo "engine checkout has no ${T}; the pin must include it" >&2; exit 3; }
if [[ -z "${LATTICE_A:-}" && -f "${OUTPUT_DIR}/host/W/equilibrium.json" ]]; then
  LATTICE_A="$("${MATSIM_PY}" -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["lattice_parameter_A"])' "${OUTPUT_DIR}/host/W/equilibrium.json")"
fi
DEST="${OUTPUT_DIR}/cascade-tde"; mkdir -p "${DEST}" "${OUTPUT_DIR}/logs"
cmd=("${MATSIM_PY}" "${T}" --mlip-config "${OUTPUT_DIR}/mlip-qualification/mlip-eval.yaml" --element W --lattice bcc
  --a "${LATTICE_A:-3.184}" --short-range zbl --zbl-justification "cascade-mlip-lux.yaml short_range: zbl"
  --window "${TDE_WINDOW_LO:-80}" "${TDE_WINDOW_HI:-120}" --out "${DEST}/tde-W.json")
if [[ "${RUN:-0}" != 1 ]]; then echo "plan (RUN=1 to execute):"; printf '  %q' "${cmd[@]}"; echo; exit 0; fi
"${cmd[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/cascade-tde.log"
