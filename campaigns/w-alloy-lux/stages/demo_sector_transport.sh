#!/usr/bin/env bash
# Stage demo_sector_transport (before radiation_inputs, which requires it): 3D neutron spectrum from the engine's generic
# EU-DEMO HCPB sector (CAD -> DAGMC -> OpenMC, scripts/neutronics). UNVALIDATED: layer thicknesses, breeder fractions
# and the source profile are partly assumed (engine docs/external/fusion-neutronics-model.md).
# Output: ${OUTPUT_DIR}/radiation/demo-sector/neutron-spectrum.json; radiation_inputs uses it when present
# (NEUTRON_SPECTRUM_FILE still wins). Login node CPU; never builds an environment.
# Env: CAD_DAGMC_ENV (default <engine>/.hpc-build/lux/cad-dagmc), OPENMC_DAGMC_ENV (default <engine>/.hpc-build/lux/openmc-dagmc),
#   DEMO_SEEDS (local seeds, default 1), DEMO_PARTICLES (default 20000), DEMO_BATCHES (default 20),
#   DEMO_SEEDS_DIR (merge the seed-*/ results of an engine array job instead of running locally).
# Exit 0: spectrum written.  Exit 5: an environment is missing.  Exit 1: geometry, transport or merge failed.
set -uo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
mkdir -p "${OUTPUT_DIR}/logs"
LOGS="${OUTPUT_DIR}/logs"; DEMO="${OUTPUT_DIR}/radiation/demo-sector"; mkdir -p "${DEMO}"
OUT="${DEMO}/neutron-spectrum.json"
SCRIPTS="${PROJECT_ROOT}/scripts/neutronics"

if [ -f "${OUT}" ]; then
  echo "DEMO SECTOR TRANSPORT: reusing ${OUT}"; exit 0
fi

SEEDS_DIR="${DEMO_SEEDS_DIR:-}"
if [ -z "${SEEDS_DIR}" ]; then
  CAD_ENV="${CAD_DAGMC_ENV:-${PROJECT_ROOT}/.hpc-build/lux/cad-dagmc}"
  OMC_ENV="${OPENMC_DAGMC_ENV:-${PROJECT_ROOT}/.hpc-build/lux/openmc-dagmc}"
  if [ ! -x "${CAD_ENV}/bin/python" ]; then
    echo "FAIL: CAD/DAGMC environment missing: ${CAD_ENV} (login node: bash campaigns/w-alloy-lux/deployments-lux/setup/build-cad-dagmc-lux.sh)"; exit 5
  fi
  if [ ! -f "${OMC_ENV}/activate.sh" ]; then
    echo "FAIL: DAGMC OpenMC environment missing: ${OMC_ENV} (OPENMC_USE_DAGMC=1 bash campaigns/w-alloy-lux/deployments-lux/setup/build-openmc-lux.sh)"; exit 5
  fi
  if [ ! -f "${DEMO}/geometry/dagmc.h5m" ]; then
    rm -rf "${DEMO}/geometry"
    "${CAD_ENV}/bin/python" -I "${SCRIPTS}/build_demo_sector.py" --out "${DEMO}/geometry" > "${LOGS}/demo-sector-geometry.log" 2>&1 \
      || { echo "FAIL: geometry build failed (see ${LOGS}/demo-sector-geometry.log):"; tail -5 "${LOGS}/demo-sector-geometry.log"; exit 1; }
  fi
  SEEDS_DIR="${DEMO}/seeds"
  rm -rf "${SEEDS_DIR}"; mkdir -p "${SEEDS_DIR}"
  for seed in $(seq 1 "${DEMO_SEEDS:-1}"); do
    ( source "${OMC_ENV}/activate.sh"
      export OPENMC_CROSS_SECTIONS OPENMC_CHAIN_FILE
      python -I "${SCRIPTS}/run_demo_sector.py" --geometry "${DEMO}/geometry" --out "${SEEDS_DIR}/seed-${seed}" --seed "${seed}" \
        --particles "${DEMO_PARTICLES:-20000}" --batches "${DEMO_BATCHES:-20}" ) > "${LOGS}/demo-sector-transport-seed-${seed}.log" 2>&1 \
      || { echo "FAIL: transport failed for seed ${seed} (see ${LOGS}/demo-sector-transport-seed-${seed}.log):"; tail -5 "${LOGS}/demo-sector-transport-seed-${seed}.log"; exit 1; }
  done
fi

"${MATSIM_PY}" "${SCRIPTS}/merge_spectra.py" "${SEEDS_DIR}" --out "${OUT}" > "${LOGS}/demo-sector-merge.log" 2>&1 \
  || { echo "FAIL: merge failed (see ${LOGS}/demo-sector-merge.log):"; tail -5 "${LOGS}/demo-sector-merge.log"; exit 1; }
echo "DEMO SECTOR TRANSPORT: ${OUT} (UNVALIDATED generic EU-DEMO HCPB sector; $(cat "${LOGS}/demo-sector-merge.log"))"
exit 0
