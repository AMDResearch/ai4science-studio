#!/usr/bin/env bash
# Stage competing_phases (before material_classification): alloy convex hull against competing phases, engine
# `matsim-agents thermodynamics competing-phases-plan|competing-phases-run` (engine PR #164). Closes the gap that
# material_classification reported as "phase stability: not assessed: no alloy hull".
# Targets: the six-element BCC cell and Re/Os-doped variants (config/competing-phases-lux.yaml); competitors: unary
# bcc/fcc/hcp and binary Laves C14/C15, A15, sigma. EXPLORATORY: MLIP only (HydraGNN branch-7 OMat24), 0 K plus ideal
# configurational entropy, fixed prototype set, DFT only as the final validation (not run), no phonon entropy. The verdict is "no lower-energy
# phase among those tried".
# Default = plan (CPU, no model: builds the target cell, counts structures, relaxes nothing). RUN=1 relaxes every
# target and competitor with the MLIP (GPU, compute node, needs approval; requires a qualified model, as the other
# MLIP stages). Resumable: relaxations.jsonl is reused.
# Inputs: CELLS (target cube edge in cells, default 4 = 128 sites), LATTICE_A (else the W a0 of host_properties).
# Output: ${OUTPUT_DIR}/competing-phases/out/competing-phases-report.json (read by classification_inputs.py).
# Exit 6: the engine checkout has no `thermodynamics competing-phases-*` (needs engine PR #164 merged and the
# campaign pin bumped to a commit containing it).
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
need() { matsim_agents "$@" --help >/dev/null 2>&1 || { echo "BLOCKED (exit 6): 'matsim-agents $*' is not in this engine checkout; use one containing engine PR #164 (not in the current pin)"; exit 6; }; }
need thermodynamics competing-phases-plan
need thermodynamics competing-phases-run
require_qualified_model
D="${OUTPUT_DIR}/competing-phases"; mkdir -p "${D}" "${OUTPUT_DIR}/logs"
export MATSIM_HYDRAGNN_LOGDIR="${MATSIM_HYDRAGNN_LOGDIR:-/unset-for-plan}"
if [[ "${RUN:-0}" == 1 ]]; then : "${MATSIM_HYDRAGNN_CHECKPOINT:?set MATSIM_HYDRAGNN_CHECKPOINT}"; fi
if [[ -z "${LATTICE_A:-}" && -f "${OUTPUT_DIR}/host/W/equilibrium.json" ]]; then
  LATTICE_A="$("${MATSIM_PY}" -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["lattice_parameter_A"])' "${OUTPUT_DIR}/host/W/equilibrium.json")"
fi
A_ARG=(); [[ -n "${LATTICE_A:-}" ]] && A_ARG=(--a "${LATTICE_A}")
"${MATSIM_PY}" "${STAGE_DIR}/build_competing_target.py" "${STAGE_DIR}/../config/alloy-sro-six-element-lux.yaml" \
  "${D}/target.extxyz" --cells "${CELLS:-4}" "${A_ARG[@]}"
CFG="${D}/competing-phases.yaml"
cp "${STAGE_DIR}/../config/competing-phases-lux.yaml" "${CFG}"
use_campaign_model "${CFG}" mlip W Ta Cr V Hf Mo Re Os
matsim_agents thermodynamics competing-phases-plan "${CFG}" 2>&1 | tee "${OUTPUT_DIR}/logs/competing-phases-plan.log"
if [[ "${RUN:-0}" != 1 ]]; then
  echo "plan only (RUN=1 relaxes with the MLIP on a compute node; needs approval). Nothing was relaxed."
  exit 0
fi
matsim_agents thermodynamics competing-phases-run "${CFG}" 2>&1 | tee "${OUTPUT_DIR}/logs/competing-phases-run.log"
echo "competing_phases done: ${D}/out/competing-phases-report.json (exploratory, MLIP only)"
