#!/usr/bin/env bash
# Stage radiation_inputs (guide step 7): SPECTRA-PKA / OpenMC. Declared BLOCKED in campaign.yaml (the launcher exits 5).
# Audit 2026-12-04: gfortran exists (/sw/lux/gcc/14.4.0/bin, not on PATH) and SPECTRA-PKA builds via
# setup/build-spectra-pka-lux.sh; OpenMC does not (parallel-only HDF5; 3.4 GB cross sections); LAMMPS/EAM absent.
# Run directly this script reports the remaining gaps and exits 5.
set -uo pipefail
bad=0
GF="${SPECTRA_PKA_FC:-$(command -v gfortran 2>/dev/null || echo /sw/lux/gcc/14.4.0/bin/gfortran)}"
[ -x "${GF}" ] || { echo "BLOCKED: no gfortran (${GF}); see setup/build-spectra-pka-lux.sh"; bad=1; }
[ -n "${SPECTRA_PKA_EXECUTABLE_PATH:-}" ] || { echo "BLOCKED: SPECTRA_PKA_EXECUTABLE_PATH unset (build it with setup/build-spectra-pka-lux.sh)"; bad=1; }
if [ -n "${MATSIM_PY:-}" ]; then
  "${MATSIM_PY}" -c 'import openmc' 2>/dev/null || { echo "BLOCKED: openmc python module absent (build-openmc-lux.sh needs a serial HDF5)"; bad=1; }
fi
[ -n "${OPENMC_CROSS_SECTIONS:-}" ] || { echo "BLOCKED: OPENMC_CROSS_SECTIONS unset (3.4 GB ENDF/B-VIII.0 data not fetched)"; bad=1; }
if [ "${bad}" -ne 0 ]; then exit 5; fi
echo "toolchain present; run matsim-agents external spectra-pka check|prepare and examples/external/openmc_activation.py per the guide (not wired yet)"
