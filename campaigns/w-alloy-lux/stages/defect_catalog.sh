#!/usr/bin/env bash
# Stage defect_catalog (stage 7a): enumerate defect states for the six-element W alloy host with the engine `defects catalog`:
# vacancy clusters, voids, SIA dumbbells/sites/clusters/crowdion, loops, V-I pairs, solute-vacancy/SIA/pair complexes (Ta,Cr,V,Hf,Mo),
# Re/Os transmutation, He/H gas complexes. plan + generate (CPU, no model) by default; RELAX=1 adds --relax (HydraGNN branch-7,
# GPU, needs approval, MATSIM_HYDRAGNN_LOGDIR and MATSIM_HYDRAGNN_CHECKPOINT). Generated under /tmp (Lustre small files), then copied.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
# Guard (exit 6): the engine at the checkout must provide the subcommand (added by engine PR #128, present at the pin).
need() { matsim_agents "$@" --help >/dev/null 2>&1 || { echo "BLOCKED: 'matsim-agents $*' is not in this engine checkout; use an engine checkout containing engine PR #128 (the campaign pin)"; exit 6; }; }
need defects catalog
mkdir -p "${OUTPUT_DIR}/logs"
export MATSIM_HYDRAGNN_LOGDIR="${MATSIM_HYDRAGNN_LOGDIR:-/unset-for-plan}"
if [[ "${RELAX:-0}" == 1 ]]; then
  : "${MATSIM_HYDRAGNN_CHECKPOINT:?set MATSIM_HYDRAGNN_CHECKPOINT}"
  RUN=1 require_qualified_model   # RELAX=1 calls the MLIP: needs the mlip_qualification record (exit 8)
fi
if [[ -z "${LATTICE_A:-}" && -f "${OUTPUT_DIR}/host/W/equilibrium.json" ]]; then
  LATTICE_A="$("${MATSIM_PY}" -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["lattice_parameter_A"])' "${OUTPUT_DIR}/host/W/equilibrium.json")"
fi
CFG="${OUTPUT_DIR}/catalog-config.yaml"
sed "s/^  lattice_parameter_A: [0-9.]*/  lattice_parameter_A: ${LATTICE_A:-3.17}/" "${STAGE_DIR}/../config/defect-catalog-lux.yaml" > "${CFG}"
use_campaign_model "${CFG}" relax.mlip W Ta Cr V Hf Mo Re Os
# He/H bubbles need engine PR #164 (in the d48ea6a5 pin; absent before): an engine without it rejects the `bubbles:` key (extra_forbidden). Drop the
# block for such an engine (161 entries instead of 173) and say so; with #164 present the config is used as shipped.
if ! grep -rqs "bubbles" src/matsim_agents/workflows/defect_catalog.py src/matsim_agents/science/defects/; then
  sed -i '/^  bubbles:/d' "${CFG}"
  echo "NOTE: this engine checkout has no gas-bubble defects (engine PR #164); the catalog is built without the 'bubbles:' block" >&2
fi
matsim_agents defects catalog plan "${CFG}" 2>&1 | tee "${OUTPUT_DIR}/logs/defect-catalog-plan.log"
RELAXFLAG=(); [[ "${RELAX:-0}" == 1 ]] && RELAXFLAG=(--relax)
TMP="$(mktemp -d "${TMPDIR:-/tmp}/walloy-catalog.XXXXXX")"
matsim_agents defects catalog generate "${CFG}" --out "${TMP}/catalog" "${RELAXFLAG[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/defect-catalog-generate.log"
rm -rf "${OUTPUT_DIR}/catalog"; cp -r "${TMP}/catalog" "${OUTPUT_DIR}/catalog"; rm -rf "${TMP}"
echo "defect_catalog done: ${OUTPUT_DIR}/catalog (relaxed: ${RELAX:-0}); exploratory, MLIP only"
