#!/usr/bin/env bash
# Stage defect_migration (guide step 6), PREPARE ONLY: build and validate vacancy-hop NEB workflows. Login node, CPU.
# Generates endpoints and QE inputs for a 16-atom W-Ta-Cr-V-Hf-Mo proxy cell, one path per magnetic state: nonmagnetic,
# ferromagnetic and two-sublattice antiferromagnetic (engine `neb prepare --magnetic-state`, same Cr survey as
# the engine campaign file at the pin plus the prepare overlay). Each state gives its own barrier; the lowest converged path is the reference, DFT decides the
# final moments. Relaxation/NEB energies need QE (resources.dft.enabled) and are dispatched separately after approval
# (neb prepare --dispatch is never run here). Needs MATSIM_PSEUDO_DIR.
# Proxy seed 2: its two Cr atoms sit on different BCC sublattices; with seed 1 both share one sublattice and no AFM exists.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
: "${MATSIM_PSEUDO_DIR:?set MATSIM_PSEUDO_DIR (pslibrary PBE PAW directory)}"
NEB_ROOT="${OUTPUT_DIR}/neb"
MAGNETIC_STATES=(nonmagnetic ferromagnetic antiferromagnetic)
mkdir -p "${OUTPUT_DIR}/logs"
CFG="${OUTPUT_DIR}/neb-config.yaml"
suffix() { case "$1" in V) echo pbe-spnl-kjpaw_psl.1.0.0.UPF ;; *) echo pbe-spn-kjpaw_psl.1.0.0.UPF ;; esac; }
{
  echo "parent: {counts: {W: 8, Ta: 2, Cr: 2, V: 2, Hf: 1, Mo: 1}, repeats: [2, 2, 2], seed: 2}"
  echo "defect: {mechanism: vacancy_hop, site: 0}"
  echo "images: {min_distance: 1.0, max_step: 1.0}"
  echo "magnetism:"
  echo "  elements:"
  echo "    Cr: {moment_muB: 1.0, qe_starting_magnetization: 0.1}"
  echo "qe:"
  echo "  n_images: 5"
  echo "  species: [W, Ta, Cr, V, Hf, Mo]"
  echo "  pseudo_dir: ${MATSIM_PSEUDO_DIR}"
  printf '  pseudopotentials: {'
  sep=""; for e in W Ta Cr V Hf Mo; do printf '%s%s: %s.%s' "${sep}" "${e}" "${e}" "$(suffix "${e}")"; sep=", "; done; echo "}"
  echo "  ecutwfc_ry: 180.0"
  echo "  ecutrho_ry: 2160.0"
  echo "  occupations: smearing"
  echo "  degauss_ry: 0.010"
  echo "  conv_thr_ry: 1.0e-9"
  echo "  kpts: [3, 3, 3]"
  echo "  nspin: 1"
  # nspin is replaced per path by --magnetic-state (1 for nonmagnetic, 2 for FM and AFM).
  echo "  magnetic_treatment: NM, FM and two-sublattice AFM paths (neb prepare --magnetic-state); lowest converged path is the reference"
} > "${CFG}"
for state in "${MAGNETIC_STATES[@]}"; do
  matsim_agents neb prepare "${CFG}" --out "${NEB_ROOT}/${state}" --magnetic-state "${state}" 2>&1 \
    | tee "${OUTPUT_DIR}/logs/neb-prepare-${state}.log"
  matsim_agents neb validate "${NEB_ROOT}/${state}" 2>&1 | tee "${OUTPUT_DIR}/logs/neb-validate-${state}.log"
done
echo "defect_migration (prepare only) done: ${MAGNETIC_STATES[*]} under ${NEB_ROOT}; no QE job was dispatched"
