#!/usr/bin/env bash
# Stage finite_temperature (stage 5): bundle host_properties + alloy_sro_mc outputs, then `thermodynamics finite-temperature`.
# CPU only. Exit 3 if the upstream stages have not produced output (they are not run by default).
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
mkdir -p "${OUTPUT_DIR}/logs" "${OUTPUT_DIR}/finite-temperature"
if [[ ! -d "${OUTPUT_DIR}/host" ]]; then echo "FAIL: ${OUTPUT_DIR}/host missing; run host_properties (RUN=1) first"; exit 3; fi
B="${OUTPUT_DIR}/finite-temperature/bundle.json"
"${MATSIM_PY}" -I "${STAGE_DIR}/assemble_ft_bundle.py" "${OUTPUT_DIR}" "${B}" "${FT_TEMPERATURES:-300,600,1000,1500}" | tee "${OUTPUT_DIR}/logs/ft-bundle.log"
matsim_agents thermodynamics finite-temperature "${B}" -o "${OUTPUT_DIR}/finite-temperature/report.json" 2>&1 | tee "${OUTPUT_DIR}/logs/ft-report.log"
