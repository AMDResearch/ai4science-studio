#!/usr/bin/env bash
# Stage kmc (stage 7c): kinetics build-network from the NEB records, validate, then kinetics kmc. EXPLORATORY (MLIP barriers; assumed
# attempt frequency unless VIBRATIONS_FILE supplies harmonic frequencies). initial_state is an entry_id from the catalog manifest (KMC_INITIAL_ENTRY = label or entry_id, default V1).
# Exit 3: NEB results missing (a dry run writes none).
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
# Guard (exit 6): the engine at the checkout must provide the subcommand (added by engine PR #128, present at the pin).
need() { matsim_agents "$@" --help >/dev/null 2>&1 || { echo "BLOCKED: 'matsim-agents $*' is not in this engine checkout; use an engine checkout containing engine PR #128 (the campaign pin)"; exit 6; }; }
need kinetics kmc; need kinetics build-network; need kinetics validate
CAT="${OUTPUT_DIR}/catalog"; NEB="${OUTPUT_DIR}/neb-mlip"; K="${OUTPUT_DIR}/kmc"
[[ -f "${NEB}/summary.json" ]] || { echo "FAIL: ${NEB}/summary.json missing; run defect_neb_mlip with DISPATCH=1 first"; exit 3; }
mkdir -p "${OUTPUT_DIR}/logs" "${K}"
sed "s#@@NEB_DIR@@#${NEB}#" "${STAGE_DIR}/../config/kmc-build-lux.yaml" > "${K}/build.yaml"
# Optional harmonic-TST prefactors (engine #133): VIBRATIONS_FILE lists per transition_id frequencies_min_THz / frequencies_saddle_THz.
if [[ -n "${VIBRATIONS_FILE:-}" ]]; then
  [[ -f "${VIBRATIONS_FILE}" ]] || { echo "FAIL: VIBRATIONS_FILE ${VIBRATIONS_FILE} not found"; exit 2; }
  echo "vibrations_file: ${VIBRATIONS_FILE}" >> "${K}/build.yaml"
fi
timed_kmc() {
  local step="$1" started rc=0
  shift
  started="$(date +%s)"
  "$@" 2>&1 | tee "${OUTPUT_DIR}/logs/kmc-${step}.log" || rc=$?
  printf '%s %s %s %s\n' "${started}" "$(date +%s)" "${rc}" "${OUTPUT_DIR}/logs/kmc-${step}.log" > "${K}/${step}.timing"
  return "${rc}"
}
timed_kmc build matsim_agents kinetics build-network "${K}/build.yaml" --out "${K}/network.json"
"${MATSIM_PY}" -I "${STAGE_DIR}/render_defect_configs.py" kmc "${CAT}" "${STAGE_DIR}/../config/kmc-lux.yaml" "${K}/network.json" "${K}/kmc.yaml" "${KMC_INITIAL_ENTRY:-V1}"
INIT="$(sed -n 's/^initial_state: //p' "${K}/kmc.yaml")"
timed_kmc validate matsim_agents kinetics validate "${K}/network.json" --initial-state "${INIT}"
timed_kmc run matsim_agents kinetics kmc "${K}/kmc.yaml" --out "${K}/out"
