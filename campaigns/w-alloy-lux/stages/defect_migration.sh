#!/usr/bin/env bash
# Stage defect_migration (guide step 6), PREPARE ONLY: build and validate a vacancy-hop NEB workflow. Login node, CPU.
# Generates endpoints and QE inputs for a 16-atom W-Ta-Cr-V-Hf-Mo proxy cell; relaxation/NEB energies need QE (resources.dft.enabled)
# and are dispatched separately after approval (neb prepare --dispatch is never run here). Needs MATSIM_PSEUDO_DIR.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
: "${MATSIM_PSEUDO_DIR:?set MATSIM_PSEUDO_DIR (pslibrary PBE PAW directory)}"
NEB_DIR="${OUTPUT_DIR}/neb"
mkdir -p "${OUTPUT_DIR}/logs"
CFG="${OUTPUT_DIR}/neb-config.yaml"
suffix() { case "$1" in V) echo pbe-spnl-kjpaw_psl.1.0.0.UPF ;; *) echo pbe-spn-kjpaw_psl.1.0.0.UPF ;; esac; }
{
  echo "parent: {counts: {W: 8, Ta: 2, Cr: 2, V: 2, Hf: 1, Mo: 1}, repeats: [2, 2, 2], seed: 1}"
  echo "defect: {mechanism: vacancy_hop, site: 0}"
  echo "images: {min_distance: 1.0, max_step: 1.0}"
  echo "qe:"
  echo "  n_images: 5"
  echo "  species: [W, Ta, Cr, V, Hf, Mo]"
  echo "  pseudo_dir: ${MATSIM_PSEUDO_DIR}"
  printf '  pseudopotentials: {'
  sep=""; for e in W Ta Cr V Hf Mo; do printf '%s%s: %s.%s' "${sep}" "${e}" "${e}" "$(suffix "${e}")"; sep=", "; done; echo "}"
  echo "  ecutwfc_ry: 100.0"
  echo "  ecutrho_ry: 1200.0"
  echo "  occupations: smearing"
  echo "  degauss_ry: 0.010"
  echo "  kpts: [3, 3, 3]"
  echo "  nspin: 1"
  echo "  magnetic_treatment: nonmagnetic proxy (Cr magnetism not yet qualified; NEB energies are diagnostic only)"
} > "${CFG}"
matsim_agents neb prepare "${CFG}" --out "${NEB_DIR}" 2>&1 | tee "${OUTPUT_DIR}/logs/neb-prepare.log"
matsim_agents neb validate "${NEB_DIR}" 2>&1 | tee "${OUTPUT_DIR}/logs/neb-validate.log"
echo "defect_migration (prepare only) done: ${NEB_DIR}; no QE job was dispatched"
