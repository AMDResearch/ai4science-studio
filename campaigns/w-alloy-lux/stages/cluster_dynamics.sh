#!/usr/bin/env bash
# Stage cluster_dynamics (after kmc and kinetics_sources): engine `matsim-agents kinetics cluster-dynamics` (#139),
# the linear and mean-field cluster master equation. EXPLORATORY, never qualified. Default = --validate (builds and
# checks the network, no solve); SOLVE=1 solves (CPU). Inputs:
#   config/cluster-dynamics-lux.yaml   complete (campaign decisions; exit 5 lists the unset ones)
#   ${OUTPUT_DIR}/kmc/network.json     kinetics build-network on the MLIP NEB records (kmc stage); exit 3 if missing
#   ${OUTPUT_DIR}/kinetics/sources.json  optional; its SourceTerms are added as `sources:` (kinetics_inputs.py merge-sources)
# Output: ${OUTPUT_DIR}/cluster-dynamics/ (config.yaml as run, validate.json or cluster-dynamics.json).
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
matsim_agents kinetics cluster-dynamics --help >/dev/null 2>&1 \
  || { echo "BLOCKED: 'matsim-agents kinetics cluster-dynamics' is not in this engine checkout (engine #139)"; exit 6; }
CONF="${STAGE_DIR}/../config/cluster-dynamics-lux.yaml"
D="${OUTPUT_DIR}/cluster-dynamics"; mkdir -p "${D}" "${OUTPUT_DIR}/logs"
NET="${OUTPUT_DIR}/kmc/network.json"
rc=0; "${MATSIM_PY}" -I "${STAGE_DIR}/kinetics_inputs.py" check "${CONF}" - || rc=$?
[[ ${rc} -eq 0 ]] || exit "${rc}"
[[ -f "${NET}" ]] || { echo "BLOCKED (exit 3): ${NET} missing; run kmc (kinetics build-network on the NEB records) first"; exit 3; }
# The network path is resolved against the config's directory by the engine: write it absolute.
NET="${NET}" "${MATSIM_PY}" -I -c 'import os,sys,yaml
c=yaml.safe_load(open(sys.argv[1])); c["transition_network"]["network"]=os.environ["NET"]
open(sys.argv[2],"w").write(yaml.safe_dump(c,sort_keys=False))' "${CONF}" "${D}/config.yaml"
if [[ -f "${OUTPUT_DIR}/kinetics/sources.json" ]]; then
  "${MATSIM_PY}" "${STAGE_DIR}/kinetics_inputs.py" merge-sources "${D}/config.yaml" "${OUTPUT_DIR}/kinetics/sources.json" "${D}/config.yaml"
else
  echo "NOTE: no ${OUTPUT_DIR}/kinetics/sources.json (kinetics_sources): the network runs without cascade sources"
fi
if [[ "${SOLVE:-0}" == 1 ]]; then
  matsim_agents kinetics cluster-dynamics "${D}/config.yaml" --out "${D}/out" 2>&1 | tee "${OUTPUT_DIR}/logs/cluster-dynamics.log"
else
  matsim_agents kinetics cluster-dynamics "${D}/config.yaml" --validate 2>&1 | tee "${D}/validate.json"
fi
[[ "${SOLVE:-0}" == 1 ]] && mode=solved || mode=validated
echo "cluster_dynamics ${mode}: ${D}; exploratory"
