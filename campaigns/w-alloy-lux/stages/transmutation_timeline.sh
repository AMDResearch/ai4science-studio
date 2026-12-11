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
  || { echo "BLOCKED (exit 6): 'matsim-agents inventory transmutation-timeline' is not in this engine checkout; use one containing engine PR #164"; exit 6; }
: "${INVENTORY_JSON:=}"
R="${OUTPUT_DIR}/radiation"; mkdir -p "${R}" "${OUTPUT_DIR}/logs"
if [[ ! -f "${INVENTORY_JSON}" ]]; then
  # No stored inventory: deplete the branch armour under its own DEMO-sector spectrum (demo_sector_transport).
  OMC_ENV="${OPENMC_ENV:-${HPC_BUILD_ROOT}/lux/openmc}/activate.sh"
  SPEC="${R}/demo-sector/neutron-spectrum.json"; ARM="${OUTPUT_DIR}/alloy-config/armour.json"
  [[ -f "${OMC_ENV}" && -f "${SPEC}" && -f "${ARM}" ]] \
    || { echo "BLOCKED (exit 3): no INVENTORY_JSON and no OpenMC env/spectrum/armour to make one (${OMC_ENV}, ${SPEC}, ${ARM})"; exit 3; }
  # Fast-spectrum chain (ENDF/B-VII.1, openmc-dev/data commit 33177226, sha256 7810731b...): the DEMO sector spectrum is hard,
  # and the bundled PWR chain is a thermal-fission chain the engine refuses for a hard spectrum.
  FAST_CHAIN="${OPENMC_FAST_CHAIN:-${HPC_BUILD_ROOT}/lux/openmc/data/chain_endfb71_fast.xml}"
  [[ -f "${FAST_CHAIN}" ]] && export OPENMC_CHAIN_FILE="${FAST_CHAIN}"
  ( set +u; source "${OMC_ENV}"; [[ -f "${FAST_CHAIN}" ]] && export OPENMC_CHAIN_FILE="${FAST_CHAIN}"; PYTHONPATH="${PROJECT_ROOT}/src" python "${STAGE_DIR}/transmutation_inventory_openmc.py" \
      "${ARM}" "${SPEC}" "${R}/openmc-depletion" ${TIMELINE_YEARS:-0.5 1 2 5} ) 2>&1 | tee "${OUTPUT_DIR}/logs/openmc-depletion.log"
  "${MATSIM_PY}" -c 'import sys; from pathlib import Path
from matsim_agents.backends.external.openmc_activation.inventory import parse_inventory
import json; inv = parse_inventory(json.loads(Path(sys.argv[1]).read_text())); Path(sys.argv[2]).write_text(inv.model_dump_json(indent=2))' \
    "${R}/openmc-depletion/inventory-raw.json" "${R}/openmc-depletion/inventory.json"
  INVENTORY_JSON="${R}/openmc-depletion/inventory.json"
  [[ -f "${INVENTORY_JSON}" ]] || { echo "FAILED: OpenMC depletion wrote no inventory"; exit 1; }
fi
# The bundled chain is ENDF/B-VIII.0 PWR (thermal); the engine then reports the table as advisory, not validated.
# hard only with the fast chain; with the PWR chain the declaration would be false, so it stays advisory.
if [[ -f "${FAST_CHAIN:-/nonexistent}" ]]; then SPECTRUM_KIND="${SPECTRUM_KIND:-hard}"; else SPECTRUM_KIND="${SPECTRUM_KIND:-demo-sector}"; fi
TIMELINE_CITATION="${TIMELINE_CITATION:-OpenMC depletion chain chain_endfb71_fast.xml (ENDF/B-VII.1 fast spectrum, openmc-dev/data 33177226) with ENDF/B-VIII.0 cross sections; spectrum: engine generic EU-DEMO HCPB sector (demo_sector_transport), one-group collapse}"
# The engine writes the depletion source term only from a chain accepted for a declared `hard` spectrum; the bundled
# ENDF/B-VIII.0 PWR chain is thermal, so with another SPECTRUM_KIND the stage writes the advisory table alone.
DEP=(); if [[ "${WRITE_DEPLETION:-0}" == 1 && "${SPECTRUM_KIND}" == hard ]]; then
  DEP=(--depletion-output "${R}/depletion.json" --depletion-elements Re,Os --n-target-atoms "${N_TARGET_ATOMS:-54}" --reservoir bulk)
fi
matsim_agents inventory transmutation-timeline "${INVENTORY_JSON}" --spectrum-kind "${SPECTRUM_KIND}" \
  --citation "${TIMELINE_CITATION}" --elements "${TIMELINE_ELEMENTS:-Re,Os,Ta,Hf,H,He}" \
  -o "${R}/transmutation-timeline.json" "${DEP[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/transmutation-timeline.log"
echo "transmutation_timeline done: ${R}/transmutation-timeline.json (bulk average, constant flux, one-group)"
