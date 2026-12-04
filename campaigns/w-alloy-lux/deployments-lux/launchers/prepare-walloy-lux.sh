#!/bin/bash
# Login-node preparation for the W-alloy campaign on Lux. Writes inputs only; submits nothing, runs no pw.x.
# usage: MATSIM_PY=<python with matsim_agents deps> MATSIM_PSEUDO_DIR=<pslibrary dir> \
#        prepare-walloy-lux.sh {kconv|full} OUT_DIR
#   kconv : 128-atom meshes k4/k6/k8 (equal k-spacing to 2x2x2/3x3x3/4x4x4 of the full cell; the configured full-cell mesh is 3x3x3 = k6),
#           then the lux-large-metal SCF overrides (beta 0.1, ndim 12, maxstep 150).
#   full  : the 18 prepared calculations (15 SCF cells of 1,022-1,025 atoms, 3 NEB endpoint records) from
#           prepare_campaign, then the same overrides on every SCF directory (not on NEB endpoint inputs).
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LUX_DIR="$(CDPATH= cd -P -- "${SCRIPT_DIR}/.." && pwd -P)"   # Studio: campaigns/w-alloy-lux/deployments-lux
PROJECT_ROOT="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout at the campaign pin)}}"
MODE="${1:?mode: kconv|full}"
OUT="${2:?output directory}"
# Lustre small-file latency made prepare_campaign not finish in 580 s (3.5 s on node-local /tmp), so generate under
# node-local /tmp and copy a tarball. Set PREP_LOCAL=0 to write straight into OUT. pw.in embeds MATSIM_PSEUDO_DIR:
# generate with the FINAL pseudo path (regenerate if it moves).
FINAL_OUT="${OUT}"
if [[ "${PREP_LOCAL:-1}" == "1" ]]; then
  WORK="$(mktemp -d "${TMPDIR:-/tmp}/walloy-prep.XXXXXX")"
  trap 'rm -rf "${WORK}"' EXIT
  OUT="${WORK}/out"
fi
PY="${MATSIM_PY:?set MATSIM_PY}"
: "${MATSIM_PSEUDO_DIR:?set MATSIM_PSEUDO_DIR (see setup/stage-pseudopotentials-lux.sh)}"
# The engine reads the UPFs from MATSIM_PSEUDO_DIR repeatedly; on Lustre that made generation take >10 min (1.9 s on
# /tmp, measured at engine b09096cf; the one-time copy of the 23 MB set from Lustre took 3.5 min on a loaded day). So generate against a node-local copy of the same files, then rewrite only the
# path string in the generated text files back to the final directory. No physics value is touched.
FINAL_PSEUDO="${MATSIM_PSEUDO_DIR}"
if [[ "${PREP_LOCAL:-1}" == "1" ]]; then
  cp -r "${FINAL_PSEUDO}" "${WORK}/pseudo"
  export MATSIM_PSEUDO_DIR="${WORK}/pseudo"
fi
# Bound BLAS/OpenMP threads: on a busy login node the default (all cores) oversubscribes badly.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
CAMPAIGN="${CAMPAIGN:-${LUX_DIR}/../config/campaign-lux.yaml}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
OVR="${LUX_DIR}/campaigns/qe-1024/apply_scf_overrides.py"

case "${MODE}" in
  kconv)
    "${PY}" "${PROJECT_ROOT}/scripts/qe_kpoint_convergence.py" prepare --campaign "${CAMPAIGN}" --out "${OUT}"
    "${PY}" "${OVR}" "${OUT}"
    ;;
  full)
    REV="$(git -C "${PROJECT_ROOT}" rev-parse HEAD)"
    CAMPAIGN="${CAMPAIGN}" OUT="${OUT}" REV="${REV}" "${PY}" - <<'PYEOF'
import os
from pathlib import Path
from matsim_agents.workflows.full_supercell_campaign import FullSupercellCampaign, prepare_campaign
cfg = FullSupercellCampaign.from_yaml(os.environ["CAMPAIGN"])
for e in prepare_campaign(cfg, Path(os.environ["OUT"]), git_revision=os.environ["REV"]):
    print(e["calc_id"], e["kind"], e["qe_atoms"], e["status"])
PYEOF
    # Directories are state-qualified (pristine_nonmagnetic, vacancy_ferromagnetic, ...); NEB (neb_*) records
    # hold endpoint structures, not SCF inputs, and are never patched.
    for f in "${OUT}"/*/pw.in; do
      d="$(basename "$(dirname "${f}")")"
      [[ "${d}" == neb_* ]] && continue
      "${PY}" "${OVR}" "${f}"
    done
    ;;
  *) echo "mode must be kconv or full" >&2; exit 2 ;;
esac
if [[ "${PREP_LOCAL:-1}" == "1" ]]; then
  grep -rlF "${WORK}/pseudo" "${OUT}" | xargs -r sed -i "s|${WORK}/pseudo|${FINAL_PSEUDO}|g"
  # campaign_manifest.json still records the node-local generation directory (a provenance string, not an input path).
  if grep -rqF "${WORK}/pseudo" "${OUT}"; then echo "warning: node-local pseudo path still present" >&2; fi
  mkdir -p "$(dirname "${FINAL_OUT}")"
  tar -C "$(dirname "${OUT}")" -czf "${FINAL_OUT}.tgz" "$(basename "${OUT}")"
  echo "wrote ${FINAL_OUT}.tgz (extract with: mkdir -p DIR && tar -xzf ${FINAL_OUT}.tgz -C DIR --strip-components=1)"
fi
echo "prepared ${MODE}; nothing submitted"
