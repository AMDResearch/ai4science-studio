#!/usr/bin/env bash
# Stage material_classification (stage 16, final): engine examples/materials_classification_runner.py (engine #161),
# which turns the cascade, cluster-dynamics and finite-temperature results into per-mechanism risk scores (swelling,
# embrittlement, transmutation, phase stability, creep) and an acceptability flag. CPU only; EXPLORATORY.
# Default = plan (checks the pin and the inputs); RUN_MODE=dispatch runs the classification. RUN_MODE comes from the
# environment, else stage_16_material_classification.run_mode, else RUN_MODE in config/STAGE_EXECUTION_CONTROL.yaml.
# Inputs, relative to ${OUTPUT_DIR} (the runner reads exactly these and refuses a report that lacks a measured field):
#   cascades/report.json                    statistics.{mean_frenkel_pairs, mean_vacancies, mean_interstitials,
#                                           cluster_fraction, survival_fraction}
#   cluster_dynamics/report.json            temperature_K, void_swelling_rate_percent_per_dpa,
#                                           steady_state.{bubble_density_m3, mean_bubble_size_nm}, crss_increase_mpa
#   finite_temperature/ft_bundle.json       temperature_K, phase_stability, thermal_expansion_percent, elastic_c44_gpa,
#                                           stacking_fault_energy_mj_m2
# The kinetics and finite-temperature temperatures must be equal (the engine refuses otherwise).
# Output: ${OUTPUT_DIR}/material-classification.{json,md}. Exit 3: an input is missing; 6: engine lacks the runner.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
RUNNER="${MATSIM_AGENTS_REPO}/examples/materials_classification_runner.py"
[[ -f "${RUNNER}" ]] || { echo "BLOCKED (exit 6): ${RUNNER} is not in this engine checkout (engine #161)"; exit 6; }

CONTROL="${STAGE_DIR}/../config/STAGE_EXECUTION_CONTROL.yaml"
mode="${RUN_MODE:-}"
if [[ -z "${mode}" ]]; then
  mode="$("${MATSIM_PY}" -I -c 'import sys,yaml
c=yaml.safe_load(open(sys.argv[1])) or {}
print((c.get("stage_16_material_classification") or {}).get("run_mode") or c.get("RUN_MODE") or "plan")' "${CONTROL}")"
fi

missing=0
for input in cascades/report.json cluster_dynamics/report.json finite_temperature/ft_bundle.json; do
  if [[ -f "${OUTPUT_DIR}/${input}" ]]; then echo "  ok       ${input}"; else echo "  MISSING  ${input}"; missing=$((missing + 1)); fi
done
if (( missing > 0 )); then
  echo "BLOCKED (exit 3): ${missing} input(s) missing under ${OUTPUT_DIR}; run cascades, cluster_dynamics and finite_temperature first"
  exit 3
fi

case "${mode}" in
  plan|validate)
    echo "material_classification planned (RUN_MODE=${mode}): inputs present; set RUN_MODE=dispatch to classify" ;;
  dispatch|run)
    mkdir -p "${OUTPUT_DIR}/logs"
    # The runner reads its inputs and writes its reports relative to the working directory.
    (cd "${OUTPUT_DIR}" && "${MATSIM_PY}" "${RUNNER}") 2>&1 | tee "${OUTPUT_DIR}/logs/material-classification.log"
    echo "material_classification done: ${OUTPUT_DIR}/material-classification.json; exploratory" ;;
  *)
    echo "ERROR: unknown RUN_MODE=${mode} (plan|dispatch)" >&2; exit 2 ;;
esac
