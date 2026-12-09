#!/usr/bin/env bash
# Stage material_classification (stage 16, final): engine examples/materials_classification_runner.py (engine #161),
# per-mechanism risk scores from the cascade, cluster-dynamics and elastic results. CPU only; EXPLORATORY.
# A mechanism whose evidence no stage computed is reported "not assessable", never scored from a default.
# Default = plan (checks the pin and the inputs, writes the transcribed inputs); RUN_MODE=dispatch classifies.
# RUN_MODE comes from the environment, else stage_16_material_classification.run_mode, else RUN_MODE in
# config/STAGE_EXECUTION_CONTROL.yaml.
# Inputs (stages/classification_inputs.py transcribes them; it documents every source and what stays null):
#   cascades/**/report.json (+ tasks/)       cascades stage, required
#   cluster-dynamics/out/cluster-dynamics.json   cluster_dynamics stage (SOLVE=1), required: the temperature. The
#                                            campaign's unit-defect model gives no swelling or hardening, so those
#                                            two mechanisms stay not assessable
#   alloy-elastic/alloy-elastic.json         alloy_elastic stage, optional: c44 for the creep mechanism
#   host/<host>/stacking_fault_gsf_110_111.json  optional context (unstable GSF of the host element)
# Output: ${OUTPUT_DIR}/material-classification/{inputs/,material-classification.json,.md}.
# Exit 3: a required input is missing; 6: the engine lacks the runner or its path options.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
RUNNER="${MATSIM_AGENTS_REPO}/examples/materials_classification_runner.py"
[[ -f "${RUNNER}" ]] && grep -q -- "--cascade-report" "${RUNNER}" \
  || { echo "BLOCKED (exit 6): ${RUNNER} is missing or lacks --cascade-report (engine #161 and #162)"; exit 6; }

CONTROL="${STAGE_DIR}/../config/STAGE_EXECUTION_CONTROL.yaml"
mode="${RUN_MODE:-}"
if [[ -z "${mode}" ]]; then
  mode="$("${MATSIM_PY}" -I -c 'import sys,yaml
c=yaml.safe_load(open(sys.argv[1])) or {}
print((c.get("stage_16_material_classification") or {}).get("run_mode") or c.get("RUN_MODE") or "plan")' "${CONTROL}")"
fi
case "${mode}" in plan|validate|dispatch|run) ;; *) echo "ERROR: unknown RUN_MODE=${mode} (plan|dispatch)" >&2; exit 2 ;; esac

D="${OUTPUT_DIR}/material-classification"; mkdir -p "${D}/inputs" "${OUTPUT_DIR}/logs"
HOST="$("${MATSIM_PY}" -I -c 'import sys,yaml
print(yaml.safe_load(open(sys.argv[1]))["parameters"]["transmutation"]["host"])' "${STAGE_DIR}/../config/application-lux.yaml")"
rc=0; "${MATSIM_PY}" -I "${STAGE_DIR}/classification_inputs.py" "${OUTPUT_DIR}" "${D}/inputs" --host "${HOST}" || rc=$?
[[ ${rc} -eq 0 ]] || exit "${rc}"

if [[ "${mode}" == plan || "${mode}" == validate ]]; then
  echo "material_classification planned (RUN_MODE=${mode}): inputs transcribed to ${D}/inputs; set RUN_MODE=dispatch to classify"
  exit 0
fi
COMPOSITION="$("${MATSIM_PY}" -I -c 'import json,os,sys,yaml
if os.environ.get("ALLOY_COMPOSITION_JSON"):
    print("".join(f"{s}{x:g}" for s, x in json.loads(os.environ["ALLOY_COMPOSITION_JSON"]).items())); sys.exit()
c=yaml.safe_load(open(sys.argv[1])); print("".join(f"{s}{x:g}" for s, x in zip(c["species"], c["mc_composition"])))' \
  "${STAGE_DIR}/../config/alloy-sro-six-element-lux.yaml")"
"${MATSIM_PY}" "${RUNNER}" --cascade-report "${D}/inputs/cascades.json" --kinetics-report "${D}/inputs/cluster_dynamics.json" \
  --ft-bundle "${D}/inputs/finite_temperature.json" --out-dir "${D}" --composition "${COMPOSITION}" \
  2>&1 | tee "${OUTPUT_DIR}/logs/material-classification.log"
echo "material_classification done: ${D}/material-classification.json; exploratory"
