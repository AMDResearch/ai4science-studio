#!/bin/bash
# Thin delegator to the engine's Lux OpenMC builder (matsim-agents #116, present at the campaign pin).
# NOT WORKING AS-IS on Lux (checked 2026-12-04): every Lux hdf5/1.14.6 module is a PARALLEL (MPI) HDF5 build, but the
# shared builder configures OpenMC with -DOPENMC_USE_MPI=off and CMake stops with "Parallel HDF5 was detected, but MPI
# was not enabled". Needs either a serial HDF5 prefix (build one, ~10 min) or an upstream change to build OpenMC with MPI
# (a gcc-14.4.0 openmpi/5.0.10 exists). The nuclear data is 3.4 GB (ENDF/B-VIII.0 HDF5) + 27 MB chain: not downloaded.
# usage: MATSIM_AGENTS_REPO=<engine checkout at the pin> OPENMC_HDF5_ROOT=<SERIAL hdf5 prefix> OPENMC_BASE_PYTHON=<python >= 3.11> \
#        [OPENMC_DATA_DIR=<existing nuclear data>] bash campaigns/w-alloy-lux/deployments-lux/setup/build-openmc-lux.sh
set -euo pipefail
REPO="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout at the campaign pin)}}"
exec bash "${REPO}/deployments/lux/setup/build-openmc-lux.sh"
