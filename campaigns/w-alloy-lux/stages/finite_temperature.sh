#!/usr/bin/env bash
# Stage finite_temperature (stage 5): bundle host_properties + alloy_sro_mc outputs, then `thermodynamics finite-temperature`.
# CPU only. Exit 3 if the upstream stages have not produced output (they are not run by default).
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
mkdir -p "${OUTPUT_DIR}/logs" "${OUTPUT_DIR}/finite-temperature"
if [[ -n "${PHASE_STUDY_WORKFLOW:-}" ]]; then
	"${MATSIM_PY}" "${STAGE_DIR}/phase_workflow.py" --plan "${PHASE_STUDY_WORKFLOW}" \
		--out "${OUTPUT_DIR}/finite-temperature/workflow" --submit --campaign-output "${OUTPUT_DIR}"
	exit 0
fi
if [[ -n "${PHASE_FREE_ENERGY_EVIDENCE:-}" ]]; then
	"${MATSIM_PY}" "${STAGE_DIR}/phase_free_energy.py" --evidence "${PHASE_FREE_ENERGY_EVIDENCE}" \
		--out "${OUTPUT_DIR}/finite-temperature/bundle.json" \
		--report "${OUTPUT_DIR}/finite-temperature/report.json" \
		2>&1 | tee "${OUTPUT_DIR}/logs/phase-free-energy.log"
	exit 0
fi
# The host_properties PLAN creates host/<el>.yaml and host/ itself, so a directory test passes with no results. The real inputs are
# the RUN results host/<el>/equilibrium.json (+ phonons.json) or the alloy stage's alloy/out/alloy.json (assemble_ft_bundle.py).
if ! compgen -G "${OUTPUT_DIR}/host/*/equilibrium.json" >/dev/null && [[ ! -f "${OUTPUT_DIR}/alloy/out/alloy.json" ]]; then
  echo "FAIL: no host_properties result (${OUTPUT_DIR}/host/<el>/equilibrium.json) and no alloy_sro_mc result (${OUTPUT_DIR}/alloy/out/alloy.json); run host_properties and alloy_sro_mc (RUN=1) first"; exit 3
fi
B="${OUTPUT_DIR}/finite-temperature/bundle.json"
if [[ -n "${PHONON_STUDY_PLAN:-}" ]]; then
	"${MATSIM_PY}" "${STAGE_DIR}/phonon_convergence.py" --plan "${PHONON_STUDY_PLAN}" \
		--mlip-config "${OUTPUT_DIR}/mlip-qualification/mlip-eval.yaml" \
		--out "${OUTPUT_DIR}/finite-temperature/phonon-studies"
fi
"${MATSIM_PY}" -I "${STAGE_DIR}/assemble_ft_bundle.py" "${OUTPUT_DIR}" "${B}" "${FT_TEMPERATURES:-300,600,1000,1500}" | tee "${OUTPUT_DIR}/logs/ft-bundle.log"
matsim_agents thermodynamics finite-temperature "${B}" -o "${OUTPUT_DIR}/finite-temperature/report.json" 2>&1 | tee "${OUTPUT_DIR}/logs/ft-report.log"
