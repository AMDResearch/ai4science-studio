#!/usr/bin/env bash
# Stage radiation_inputs (guide step 7): SPECTRA-PKA / OpenMC. BLOCKED on Lux as of 2026-12-03: no gfortran for
# SPECTRA-PKA and no OpenMC build. This script reports the blockers and exits 5 until they are resolved.
set -uo pipefail
bad=0
command -v gfortran >/dev/null 2>&1 || { echo "BLOCKED: no gfortran on PATH (SPECTRA-PKA build; build-spectra-pka-lux.sh)"; bad=1; }
if [ -n "${MATSIM_PY:-}" ]; then
  "${MATSIM_PY}" -c 'import openmc' 2>/dev/null || { echo "BLOCKED: openmc python module absent (build-openmc-lux.sh)"; bad=1; }
fi
[ -n "${OPENMC_CROSS_SECTIONS:-}" ] || { echo "BLOCKED: OPENMC_CROSS_SECTIONS unset"; bad=1; }
[ -n "${SPECTRA_PKA_EXECUTABLE_PATH:-}" ] || { echo "BLOCKED: SPECTRA_PKA_EXECUTABLE_PATH unset"; bad=1; }
if [ "${bad}" -ne 0 ]; then exit 5; fi
echo "toolchain present; run matsim-agents external spectra-pka check|prepare and examples/external/openmc_activation.py per the guide (not wired yet)"
