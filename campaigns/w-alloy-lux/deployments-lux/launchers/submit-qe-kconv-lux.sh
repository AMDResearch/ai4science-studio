#!/bin/bash
# Submit (or, by default, only PRINT) the 128-atom k-point convergence job on Lux.
# usage: [ACCOUNT=<csc709|ven136|lrn130>, default csc709] KCONV_DIR=<dir> [MESHES="4"] [NODES=1] [WALLTIME=04:00:00] \
#        [QOS=<name>] [PARTITION=<name>] [LOG_DIR=<dir>] [SUBMIT=1] submit-qe-kconv-lux.sh
# NODES, WALLTIME and (when it differs from the job default of one pool per rank) NPOOL come from the launch plan
# (LAUNCH_PLAN=<launch-plan.json> or AI4S_PYTHON set; see setup/lux-launch-plan.sh) when a workloads row matches
# (n_atoms = KCONV_N_ATOMS, default 128; n_kpoints = the mesh when MESHES is a single value); an explicit variable always wins,
# and with no plan row the literals below apply. The plan's site partition becomes `-p` on the command line (PARTITION overrides).
# Slurm logs go to LOG_DIR (default OUTPUT_DIR/logs, else KCONV_DIR/slurm-logs), never into the repo worktree.
# Cells above 128 atoms are REFUSED (exit 7) without a validated workloads row of more than 1 node: the fixed 1-node npool-8 shape runs out of host
# memory at 250 atoms and overflows a 32-bit record at 432 atoms (campaign owner's measurements; setup/lux-launch-plan.sh).
# Without SUBMIT=1 nothing is submitted. QOS is passed only if you set it: check `sacctmgr show qos`
# first (the repo never assumes a QoS name on Lux). The account is on the command line, never #SBATCH -A.
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LUX_DIR="$(CDPATH= cd -P -- "${SCRIPT_DIR}/.." && pwd -P)"   # Studio: campaigns/w-alloy-lux/deployments-lux
PROJECT_ROOT="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout at the campaign pin)}}"
ACCOUNT="${ACCOUNT:-csc709}"   # default csc709 (ven136 Lustre degraded 2026-12); ven136 and lrn130 also allowed
case "${ACCOUNT}" in ven136|csc709|lrn130) ;; *) echo "ACCOUNT must be csc709, ven136 or lrn130, got: ${ACCOUNT}" >&2; exit 2 ;; esac
KCONV_DIR="${KCONV_DIR:?set KCONV_DIR}"
MESHES="${MESHES:-4 6 8}"
# shellcheck disable=SC1091
source "${LUX_DIR}/setup/lux-launch-plan.sh"
read -r -a MESH_LIST <<<"${MESHES}"
# The cell size: KCONV_N_ATOMS (default 128), raised to the largest `nat` of the prepared inputs in KCONV_DIR so the size guard sees the real cell.
KCONV_ATOMS="${KCONV_N_ATOMS:-128}"; _nat="$(lux_cell_atoms "${KCONV_DIR}")"
[[ -z "${_nat}" || "${_nat}" -le "${KCONV_ATOMS}" ]] || KCONV_ATOMS="${_nat}"
lux_plan_load "${KCONV_ATOMS}" "$([[ ${#MESH_LIST[@]} -eq 1 ]] && echo "${MESH_LIST[0]}")"
NODES="${NODES:-${PLAN_NODES:-1}}"
# Above 128 atoms the fixed 1-node npool-8 default is refused: a validated plan row (more than 1 node) is required (see setup/lux-launch-plan.sh).
lux_shape_guard "${KCONV_ATOMS}" "${NODES}" || exit 7
WALLTIME="${WALLTIME:-${PLAN_WALLTIME:-04:00:00}}"
PARTITION="${PARTITION:-${PLAN_PARTITION:-}}"
NPOOL_EXPORT=""   # the job defaults NPOOL to the rank count; forward a plan npool only when it differs and the node count is the plan's
[[ -n "${NPOOL:-}" || -z "${PLAN_NPOOL}" || "${NODES}" != "${PLAN_NODES}" || "${PLAN_NPOOL}" == "${PLAN_RANKS}" ]] || NPOOL_EXPORT=",NPOOL=${PLAN_NPOOL}"
# A row with fewer ranks per node than GPUs (250/432 atoms: host RAM) must reach lux_srun_pw.
[[ -n "${RANKS_PER_NODE:-}" || -z "${PLAN_RPN}" || "${NODES}" != "${PLAN_NODES}" ]] || NPOOL_EXPORT="${NPOOL_EXPORT},RANKS_PER_NODE=${PLAN_RPN}"
LOG_DIR="${LOG_DIR:-${OUTPUT_DIR:+${OUTPUT_DIR}/logs}}"
LOG_DIR="${LOG_DIR:-${KCONV_DIR}/slurm-logs}"
# Site launch facts for lux-qe-env.sh (A8): LUX_SITE_VALUES if given, else rendered into LOG_DIR when AI4S_PYTHON is set (only on SUBMIT=1).
SITE_EXPORT=""
if [[ -n "${LUX_SITE_VALUES:-}" ]]; then
  SITE_EXPORT=",LUX_SITE_VALUES=${LUX_SITE_VALUES}"
elif [[ -n "${AI4S_PYTHON:-}" ]]; then
  if [[ "${SUBMIT:-0}" != "1" ]]; then
    SITE_EXPORT=",LUX_SITE_VALUES=${LOG_DIR}/site-launch.tsv"
  else
    mkdir -p "${LOG_DIR}"
    if lux_site_values_render "${LOG_DIR}/site-launch.tsv"; then SITE_EXPORT=",LUX_SITE_VALUES=${LOG_DIR}/site-launch.tsv"
    else echo "warning: could not render the site launch values; the job keeps the built-in defaults" >&2; fi
  fi
fi
QOS_ARGS=()
[[ -n "${QOS:-}" ]] && QOS_ARGS=(-q "${QOS}")
PART_ARGS=()
[[ -n "${PARTITION}" ]] && PART_ARGS=(-p "${PARTITION}")
CMD=(sbatch --parsable -A "${ACCOUNT}" "${QOS_ARGS[@]}" "${PART_ARGS[@]}" -N "${NODES}" -t "${WALLTIME}"
     -o "${LOG_DIR}/%x-%j.out" -e "${LOG_DIR}/%x-%j.err"
     --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},LUX_DIR=${LUX_DIR},KCONV_DIR=${KCONV_DIR},MESHES=${MESHES}${NPOOL_EXPORT}${SITE_EXPORT}"
     "${LUX_DIR}/campaigns/qe-1024/qe_kconv_job.sbatch")
if [[ "${SUBMIT:-0}" == "1" ]]; then
  mkdir -p "${LOG_DIR}"   # sbatch does not create the -o/-e directory
  "${CMD[@]}"
else
  # (2026-12-04: the message used to sit inside the printf format, so it was repeated before every argument)
  echo "DRY RUN (set SUBMIT=1 to submit):"; printf '  %q' "${CMD[@]}"; echo
fi
