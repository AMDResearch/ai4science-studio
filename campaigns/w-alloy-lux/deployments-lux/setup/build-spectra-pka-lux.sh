#!/bin/bash
# Thin delegator to the engine's Lux builder (added upstream in matsim-agents #116; present at the campaign pin).
# Validated 2026-12-04 on a Lux login node: gfortran 14.4.0, built in ~14 s, smoke-test ZR.indexes identical to upstream.
# gfortran is NOT missing: it lives in /sw/lux/gcc/14.4.0/bin and is not put on PATH by the gcc module; the engine
# wrapper resolves it (override with SPECTRA_PKA_FC). Serial Fortran: never use make -j.
# usage: MATSIM_AGENTS_REPO=<engine checkout at the pin> [SPECTRA_PKA_DIR=<build dir>] [SPECTRA_PKA_SMOKE_DIR=<dir>] \
#        bash campaigns/w-alloy-lux/deployments-lux/setup/build-spectra-pka-lux.sh
# Defaults build under <engine>/.hpc-build/lux/; set SPECTRA_PKA_DIR to a node-local or project path to keep the engine tree clean.
# Needs internet for the clone (login node; retry on "Connection reset"). No allocation required.
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout)}}"
export SPECTRA_PKA_DIR="${SPECTRA_PKA_DIR:-${REPO}/.hpc-build/lux/SPECTRA-PKA}"
export SPECTRA_PKA_SMOKE_DIR="${SPECTRA_PKA_SMOKE_DIR:-${REPO}/.hpc-build/lux/spectra-pka-smoke}"
exec bash "${REPO}/deployments/common/setup/build-spectra-pka.sh"
