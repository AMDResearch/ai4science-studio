#!/bin/bash
# Submit (or, by default, only PRINT) the 128-atom k-point convergence job on Lux.
# usage: [ACCOUNT=<csc709|ven136|lrn130>, default csc709] KCONV_DIR=<dir> [MESHES="4"] [NODES=1] [WALLTIME=04:00:00] \
#        [QOS=<name>] [SUBMIT=1] submit-qe-kconv-lux.sh
# Without SUBMIT=1 nothing is submitted. QOS is passed only if you set it: check `sacctmgr show qos`
# first (the repo never assumes a QoS name on Lux). The account is on the command line, never #SBATCH -A.
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LUX_DIR="$(CDPATH= cd -P -- "${SCRIPT_DIR}/.." && pwd -P)"   # Studio: campaigns/w-alloy-lux/deployments-lux
PROJECT_ROOT="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout at the campaign pin)}}"
ACCOUNT="${ACCOUNT:-csc709}"   # default csc709 (ven136 Lustre degraded 2026-12); ven136 and lrn130 also allowed
case "${ACCOUNT}" in ven136|csc709|lrn130) ;; *) echo "ACCOUNT must be csc709, ven136 or lrn130, got: ${ACCOUNT}" >&2; exit 2 ;; esac
KCONV_DIR="${KCONV_DIR:?set KCONV_DIR}"
NODES="${NODES:-1}"
WALLTIME="${WALLTIME:-04:00:00}"
MESHES="${MESHES:-4 6 8}"
QOS_ARGS=()
[[ -n "${QOS:-}" ]] && QOS_ARGS=(-q "${QOS}")
CMD=(sbatch --parsable -A "${ACCOUNT}" "${QOS_ARGS[@]}" -N "${NODES}" -t "${WALLTIME}"
     --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},LUX_DIR=${LUX_DIR},KCONV_DIR=${KCONV_DIR},MESHES=${MESHES}"
     "${LUX_DIR}/campaigns/qe-1024/qe_kconv_job.sbatch")
if [[ "${SUBMIT:-0}" == "1" ]]; then
  "${CMD[@]}"
else
  # (2026-12-04: the message used to sit inside the printf format, so it was repeated before every argument)
  echo "DRY RUN (set SUBMIT=1 to submit):"; printf '  %q' "${CMD[@]}"; echo
fi
