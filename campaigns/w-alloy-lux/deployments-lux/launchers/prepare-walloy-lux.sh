#!/bin/bash
# Login-node preparation for the W-alloy campaign on Lux. Writes inputs only; submits nothing, runs no pw.x.
# usage: MATSIM_PY=<python with matsim_agents deps> MATSIM_PSEUDO_DIR=<pslibrary dir> \
#        prepare-walloy-lux.sh full OUT_DIR
#   full  : the 18 prepared calculations (15 SCF cells of 1,022-1,025 atoms, 3 NEB endpoint records) from
##           prepare_campaign. With AI4S_SCF_PROFILE (campaign engine.scf_profile) the engine writes the solver
#           settings itself; without it the lux-large-metal overrides (beta 0.1, ndim 12, maxstep 150) are applied to
#           every SCF directory (not to NEB endpoint inputs).
# The former kconv mode (128-atom k-point test) was removed on 2026-12-05: the k floor is the owner's decision.
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LUX_DIR="$(CDPATH= cd -P -- "${SCRIPT_DIR}/.." && pwd -P)"   # Studio: campaigns/w-alloy-lux/deployments-lux
PROJECT_ROOT="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout at the campaign pin)}}"
MODE="${1:?mode: full}"
OUT="${2:?output directory}"
# Lustre small-file latency made prepare_campaign not finish in 580 s (3.5 s on node-local /tmp), so generate under
# node-local /tmp and copy a tarball. Set PREP_LOCAL=0 to write straight into OUT. pw.in embeds MATSIM_PSEUDO_DIR:
# the node-local copy's path is rewritten to the FINAL pseudo path below (regenerate if that moves).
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
# AI4S_SCF_PROFILE (campaign engine.scf_profile) names an engine SCF-solver profile (engine PR #163, in engine.commit).
# With a profile the engine writes the values into pw.in itself (with_scf_profile) and apply_scf_overrides.py is not run;
# without one the legacy lux-large-metal overrides below apply. An unknown name fails in the engine.
SCF_PROFILE="${AI4S_SCF_PROFILE:-}"

case "${MODE}" in
  full)
    REV="$(git -C "${PROJECT_ROOT}" rev-parse HEAD)"
    CAMPAIGN="${CAMPAIGN}" OUT="${OUT}" REV="${REV}" SCF_PROFILE="${SCF_PROFILE}" "${PY}" - <<'PYEOF'
import os
from pathlib import Path
from matsim_agents.workflows.full_supercell_campaign import FullSupercellCampaign, prepare_campaign
cfg = FullSupercellCampaign.from_yaml(os.environ["CAMPAIGN"]).with_scf_profile(os.environ.get("SCF_PROFILE") or None)
print("scf_profile:", cfg.qe.scf_profile)
for e in prepare_campaign(cfg, Path(os.environ["OUT"]), git_revision=os.environ["REV"]):
    print(e["calc_id"], e["kind"], e["qe_atoms"], e["status"])
PYEOF
    ;;
  *) echo "mode must be full (the kconv mode was removed)" >&2; exit 2 ;;
esac
if [[ "${PREP_LOCAL:-1}" == "1" ]]; then
  grep -rlF "${WORK}/pseudo" "${OUT}" | xargs -r sed -i "s|${WORK}/pseudo|${FINAL_PSEUDO}|g"
  # campaign_manifest.json still records the node-local generation directory (a provenance string, not an input path).
  if grep -rqF "${WORK}/pseudo" "${OUT}"; then echo "warning: node-local pseudo path still present" >&2; fi
fi
# Legacy SCF overrides (only without an engine profile) last, after the path rewrite, so the recorded patched sha256 is
# that of the file that runs. Directories are state-qualified (pristine_nonmagnetic, vacancy_ferromagnetic, ...); NEB
# (neb_*) records hold endpoint structures, not SCF inputs, and are never patched.
if [[ -z "${SCF_PROFILE}" ]]; then
  for f in "${OUT}"/*/pw.in; do
    d="$(basename "$(dirname "${f}")")"
    [[ "${d}" == neb_* ]] && continue
    "${PY}" "${OVR}" "${f}"
  done
else
  echo "scf_profile ${SCF_PROFILE}: written by the engine; apply_scf_overrides.py not run"
fi
if [[ "${PREP_LOCAL:-1}" == "1" ]]; then
  mkdir -p "$(dirname "${FINAL_OUT}")"
  tar -C "$(dirname "${OUT}")" -czf "${FINAL_OUT}.tgz" "$(basename "${OUT}")"
  echo "wrote ${FINAL_OUT}.tgz (extract with: mkdir -p DIR && tar -xzf ${FINAL_OUT}.tgz -C DIR --strip-components=1)"
fi
echo "prepared ${MODE}; nothing submitted"
