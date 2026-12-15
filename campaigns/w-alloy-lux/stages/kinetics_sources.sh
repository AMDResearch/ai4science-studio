#!/usr/bin/env bash
# Stage kinetics_sources (between cascades and cluster_dynamics): cluster source terms from the PKA spectrum and the
# cascade yields, with engine `matsim-agents kinetics build-sources` (#140). EXPLORATORY: the yields come from MLIP
# cascades. CPU, seconds; files in, files out.
#   1. config/kinetics-sources-lux.yaml [build_sources] must be complete (campaign decisions; exit 5 lists the unset ones)
#   2. the cascade report must hold per-bin yields: report.json `cascade_sources`, present when the cascade config
#      carried the [cascade_sources] block (stages/cascades.sh adds it once complete). No report yet: exit 3
#      (the cascade ensemble is blocked until a model passes mlip_qualification).
#   3. engine `kinetics write-yields`: report.json -> yields.json carrying the identity of the spectrum the cascades
#      sampled (it refuses any other spectrum, and reports not on reaction_products), then build-sources.
#      Engines without write-yields (before #150, e.g. 844b89dc; the d48ea6a5 pin has it): exit 6.
# Inputs: CASCADE_REPORT (default: the one ${OUTPUT_DIR}/cascades/**/report.json), REACTION_SPECTRUM (default
# ${OUTPUT_DIR}/radiation/pka-spectrum-reaction.json, written by pka_spectra), CASCADE_SPECTRUM (the file the cascades
# sampled; default ${OUTPUT_DIR}/radiation/pka-spectrum-cascade.json; same yield identity as REACTION_SPECTRUM),
# DEPLETION (optional --depletion JSON: solute production that is not a PKA recoil, e.g. Re/Os from (n,gamma) on W,
# with provenance).
# Output: ${OUTPUT_DIR}/kinetics/sources.json (SourceTerm records, host composition drift, light-ion rates).
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
matsim_agents kinetics build-sources --help >/dev/null 2>&1 \
  || { echo "BLOCKED: 'matsim-agents kinetics build-sources' is not in this engine checkout (engine #140)"; exit 6; }
CONF="${STAGE_DIR}/../config/kinetics-sources-lux.yaml"
K="${OUTPUT_DIR}/kinetics"; mkdir -p "${K}" "${OUTPUT_DIR}/logs"
SPEC="${REACTION_SPECTRUM:-${OUTPUT_DIR}/radiation/pka-spectrum-reaction.json}"
[[ -f "${SPEC}" ]] || { echo "FAIL: ${SPEC} missing; run pka_spectra (export_pka_spectrum.py writes the reaction-labelled spectrum)"; exit 3; }
rc=0
"${MATSIM_PY}" -I "${STAGE_DIR}/kinetics_inputs.py" check "${CONF}" build_sources --spectrum "${SPEC}" || rc=$?
[[ ${rc} -eq 0 ]] || exit "${rc}"
"${MATSIM_PY}" -I "${STAGE_DIR}/kinetics_inputs.py" section "${CONF}" build_sources "${K}/build-sources.json"
# The engine model validates the mappings (unit states, one n_target_atoms) before any cascade exists.
"${MATSIM_PY}" -c 'import json,sys
from matsim_agents.workflows.radiation.build_sources import SourceBuildConfig
SourceBuildConfig.model_validate(json.load(open(sys.argv[1]))); print("build-sources config: valid")' "${K}/build-sources.json"
matsim_agents kinetics write-yields --help >/dev/null 2>&1 \
  || { echo "BLOCKED (exit 6): 'matsim-agents kinetics write-yields' is not in this engine checkout (engine #150; the pin d48ea6a5 has it); build-sources would refuse yields without the spectrum identity"; exit 6; }
REPORT="${CASCADE_REPORT:-}"
if [[ -z "${REPORT}" ]]; then
  mapfile -t found < <(find "${OUTPUT_DIR}/cascades" -name report.json 2>/dev/null | sort)
  [[ ${#found[@]} -le 1 ]] || { echo "FAIL: several cascade reports; set CASCADE_REPORT to one of: ${found[*]}"; exit 2; }
  REPORT="${found[0]:-}"
fi
if [[ -z "${REPORT}" || ! -f "${REPORT}" ]]; then
  echo "BLOCKED (exit 3): no cascade report with yields yet; the cascade ensemble waits for a model that passes mlip_qualification"
  exit 3
fi
CSPEC="${CASCADE_SPECTRUM:-${OUTPUT_DIR}/radiation/pka-spectrum-cascade.json}"
[[ -f "${CSPEC}" ]] || { echo "FAIL: ${CSPEC} missing (the spectrum the cascades sampled; set CASCADE_SPECTRUM)"; exit 3; }
matsim_agents kinetics write-yields "${REPORT}" --spectrum "${CSPEC}" --out "${K}/yields.json"
# transmutation_timeline writes radiation/depletion.json (Re/Os from the OpenMC depletion) when its chain is accepted for a hard spectrum.
[[ -z "${DEPLETION:-}" && -f "${OUTPUT_DIR}/radiation/depletion.json" ]] && DEPLETION="${OUTPUT_DIR}/radiation/depletion.json"
DEP=(); [[ -n "${DEPLETION:-}" ]] && DEP=(--depletion "${DEPLETION}")
matsim_agents kinetics build-sources "${SPEC}" --yields "${K}/yields.json" --config "${K}/build-sources.json" \
  --out "${K}/sources.json" "${DEP[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/kinetics-build-sources.log"
echo "kinetics_sources done: ${K}/sources.json (exploratory: MLIP cascade yields)"
