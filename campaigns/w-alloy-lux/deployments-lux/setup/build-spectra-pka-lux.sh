#!/bin/bash
# SPECTRA-PKA is serial Fortran; the shared builder needs only a gfortran on PATH (login node, internet).
# Confines the checkout under <repo>/.hpc-build/lux/. Validated on Frontier only (gfortran 7.5): after the
# first Lux build compare the smoke-test output (ZR.indexes) with the Frontier record in docs/external/spectra-pka.md.
# usage: [SPECTRA_PKA_FC=<gfortran>] bash campaigns/w-alloy-lux/deployments-lux/setup/build-spectra-pka-lux.sh
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout)}}"
export SPECTRA_PKA_DIR="${SPECTRA_PKA_DIR:-${REPO}/.hpc-build/lux/SPECTRA-PKA}"
export SPECTRA_PKA_SMOKE_DIR="${SPECTRA_PKA_SMOKE_DIR:-${REPO}/.hpc-build/lux/spectra-pka-smoke}"
exec bash "${REPO}/deployments/common/setup/build-spectra-pka.sh"
