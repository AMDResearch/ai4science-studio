#!/bin/bash
# Thin delegator to the engine's CAD-to-DAGMC builder (conda env with cadquery, gmsh, cad_to_dagmc) for stage demo_sector_transport.
# Builds under <engine>/.hpc-build/lux/cad-dagmc and writes a conda lockfile next to it; needs internet and takes ~15 min on Lustre.
# The DAGMC OpenMC build is separate: OPENMC_USE_DAGMC=1 bash campaigns/w-alloy-lux/deployments-lux/setup/build-openmc-lux.sh
# usage: MATSIM_AGENTS_REPO=<engine checkout at the pin> [LUX_CONDA=<conda>] [CAD_DAGMC_LOCKFILE=<explicit lockfile>] \
#        bash campaigns/w-alloy-lux/deployments-lux/setup/build-cad-dagmc-lux.sh
set -euo pipefail
REPO="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout)}}"
ENGINE_SCRIPT="${REPO}/deployments/lux/setup/build-cad-dagmc-lux.sh"
[[ -f "${ENGINE_SCRIPT}" ]] || { echo "engine installer not found: ${ENGINE_SCRIPT}" >&2; exit 2; }
exec bash "${ENGINE_SCRIPT}" "$@"
