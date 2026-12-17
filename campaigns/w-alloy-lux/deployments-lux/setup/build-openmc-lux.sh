#!/bin/bash
# Build OpenMC on a Lux LOGIN node by running the engine's validated installer,
# deployments/lux/setup/build-openmc-lux.sh in the pinned matsim-agents checkout. All artifacts
# go under <engine>/.hpc-build/lux/ (openmc/, a serial HDF5, and with OPENMC_USE_DAGMC=1 the
# DAGMC build and its libraries). Every option is passed through by environment; see the
# header of the engine script for the full list (OPENMC_BASE_PYTHON, OPENMC_HDF5_ROOT,
# LUX_CONDA, OPENMC_CXX/OPENMC_CC, OPENMC_DATA_DIR, OPENMC_USE_DAGMC).
#
# usage: MATSIM_AGENTS_REPO=<engine checkout> OPENMC_BASE_PYTHON=<python >= 3.11> \
#        bash campaigns/w-alloy-lux/deployments-lux/setup/build-openmc-lux.sh
set -euo pipefail
REPO="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout)}}"
ENGINE_SCRIPT="${REPO}/deployments/lux/setup/build-openmc-lux.sh"
[[ -f "${ENGINE_SCRIPT}" ]] || { echo "engine installer not found: ${ENGINE_SCRIPT}" >&2; exit 2; }
exec bash "${ENGINE_SCRIPT}" "$@"
