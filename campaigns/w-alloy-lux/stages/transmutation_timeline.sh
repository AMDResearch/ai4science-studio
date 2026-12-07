#!/usr/bin/env bash
# Stage transmutation_timeline (before kinetics_sources): atoms of Re, Os, Ta, Hf, H and He per initial atom versus
# irradiation time, from a STORED OpenMC depletion inventory, engine `matsim-agents inventory transmutation-timeline`
# (engine PR #164). CPU, seconds; OpenMC is not run here. Optionally writes a DepletionInput for kinetics_sources
# (--depletion-output): the mean Re/Os production rate over the irradiated span.
# Inputs (no default for any of them: they are decisions with provenance):
#   INVENTORY_JSON       inventory.json with SEVERAL irradiated steps (several durations). Required, exit 3 if unset.
#   SPECTRUM_KIND        must be `hard` for the chain to be accepted (a thermal-fission chain gives an advisory table
#                        and no depletion file). Required.
#   TIMELINE_CITATION    citation of the depletion chain and spectrum. Required.
#   TIMELINE_ELEMENTS    elements to report (default Re,Os,Ta,Hf,H,He).
#   WRITE_DEPLETION=1    also write ${OUTPUT_DIR}/radiation/depletion.json (needs N_TARGET_ATOMS, the same value as
#                        build_sources.defect_sources in config/kinetics-sources-lux.yaml and as volume_m3 of
#                        cluster-dynamics-lux.yaml; default 54, the round-0 cell). kinetics_sources.sh reads it
#                        when DEPLETION=<that path> is set. The 54-atom cell holds one solute atom per mapping, so the rate is per
#                        that cell and is a bulk average (no defect-site or segregation information).
# Output: ${OUTPUT_DIR}/radiation/transmutation-timeline.json.
# Exit 3: inputs missing; 2: the engine refused the chain/spectrum declaration; 6: engine lacks the subcommand.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
matsim_agents inventory transmutation-timeline --help >/dev/null 2>&1 \
  || { echo "BLOCKED (exit 6): 'matsim-agents inventory transmutation-timeline' is not in this engine checkout; use one containing engine PR #164 (not in the current pin)"; exit 6; }
: "${INVENTORY_JSON:=}"
[[ -f "${INVENTORY_JSON}" ]] || { echo "BLOCKED (exit 3): set INVENTORY_JSON to an OpenMC inventory.json with several irradiated steps"; exit 3; }
[[ -n "${SPECTRUM_KIND:-}" && -n "${TIMELINE_CITATION:-}" ]] \
  || { echo "BLOCKED (exit 3): set SPECTRUM_KIND (hard|...) and TIMELINE_CITATION; there is no default"; exit 3; }
R="${OUTPUT_DIR}/radiation"; mkdir -p "${R}" "${OUTPUT_DIR}/logs"
DEP=(); if [[ "${WRITE_DEPLETION:-0}" == 1 ]]; then
  DEP=(--depletion-output "${R}/depletion.json" --depletion-elements Re,Os --n-target-atoms "${N_TARGET_ATOMS:-54}" --reservoir bulk)
fi
matsim_agents inventory transmutation-timeline "${INVENTORY_JSON}" --spectrum-kind "${SPECTRUM_KIND}" \
  --citation "${TIMELINE_CITATION}" --elements "${TIMELINE_ELEMENTS:-Re,Os,Ta,Hf,H,He}" \
  -o "${R}/transmutation-timeline.json" "${DEP[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/transmutation-timeline.log"
echo "transmutation_timeline done: ${R}/transmutation-timeline.json (bulk average, constant flux, one-group)"
