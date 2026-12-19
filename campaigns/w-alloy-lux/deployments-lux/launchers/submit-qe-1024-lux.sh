#!/bin/bash
# Submit (or, by default, only PRINT) one full 1,024-atom SCF job on Lux.
# usage: [ACCOUNT=<csc709|ven136|lrn130>, default csc709] CALC_DIR=<dir with pw.in> [NODES=16] [WALLTIME=03:00:00] \
#        [QOS=<name>] [PARTITION=<name>] [LOG_DIR=<dir>] [SUBMIT=1] submit-qe-1024-lux.sh
# NODES, WALLTIME and NPOOL come from the launch plan (LAUNCH_PLAN=<launch-plan.json> or AI4S_PYTHON set; setup/lux-launch-plan.sh)
# when a workloads row matches (n_atoms = CALC_N_ATOMS, default 1024); an explicit variable always wins; with no plan row the literals
# below apply (16 nodes, 03:00:00: the owner's 1,024-atom rule; the job script defaults NPOOL to 4 at 8 or 16 nodes). The plan row for 1,024 atoms is in campaign.yaml resources.dft.workloads. The plan's site partition becomes `-p`
# (PARTITION overrides). Slurm logs go to LOG_DIR (default OUTPUT_DIR/logs, else CALC_DIR/slurm-logs), never into the repo worktree.
# Cells above 128 atoms other than 1,024 are REFUSED (exit 7) without a validated workloads row: the fixed 1-node npool-8 shape runs out of host memory at
# 250 atoms and overflows a 32-bit record at 432 atoms (campaign owner's measurements; setup/lux-launch-plan.sh).
# Requires an approved node-hour budget; see material_science/models/matsim-agents/recipes/w-alloy-lux/runbook.md. With SUBMIT=1 also set
#   OUTPUT_DIR=<run dir> BUDGET_NODE_HOURS=<amount in the signed dft_1024_scf approval> [BUDGET_SCOPE=dft_1024_scf] (or BUDGET_RESERVED=1 when already reserved).
# dft_1024_scf is an approval scope name only; it is not a campaign stage (removed as in Max's tree, 881528e).
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LUX_DIR="$(CDPATH= cd -P -- "${SCRIPT_DIR}/.." && pwd -P)"   # Studio: campaigns/w-alloy-lux/deployments-lux
PROJECT_ROOT="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout at the campaign pin)}}"
ACCOUNT="${ACCOUNT:-csc709}"   # default csc709 (ven136 Lustre degraded 2026-12); ven136 and lrn130 also allowed
case "${ACCOUNT}" in ven136|csc709|lrn130) ;; *) echo "ACCOUNT must be csc709, ven136 or lrn130, got: ${ACCOUNT}" >&2; exit 2 ;; esac
if [[ -z "${CALC_DIR:-}" && -f "${OUTPUT_DIR:-}/campaign-inputs.tgz" ]]; then
  # generate_inputs wrote the campaign-lux.yaml cells (180/2160 Ry, k 3x3x3); the guide's SCF is the pristine nonmagnetic one
  [[ -f "${OUTPUT_DIR}/campaign-inputs/pristine_nonmagnetic/pw.in" ]] || { mkdir -p "${OUTPUT_DIR}/campaign-inputs" &&
    tar -xzf "${OUTPUT_DIR}/campaign-inputs.tgz" -C "${OUTPUT_DIR}/campaign-inputs" --strip-components=1; }
  CALC_DIR="${OUTPUT_DIR}/campaign-inputs/pristine_nonmagnetic"
fi
CALC_DIR="${CALC_DIR:?set CALC_DIR}"
# shellcheck disable=SC1091
source "${LUX_DIR}/setup/lux-launch-plan.sh"
# The cell size: CALC_N_ATOMS if given, else the `nat` of CALC_DIR/pw.in, else 1024; the larger of CALC_N_ATOMS and the real `nat` when both exist.
CALC_ATOMS="${CALC_N_ATOMS:-}"; _nat="$(lux_cell_atoms "${CALC_DIR}")"
if [[ -z "${CALC_ATOMS}" ]]; then CALC_ATOMS="${_nat:-1024}"; elif [[ -n "${_nat}" && "${_nat}" -gt "${CALC_ATOMS}" ]]; then CALC_ATOMS="${_nat}"; fi
lux_plan_load "${CALC_ATOMS}"
NODES="${NODES:-${PLAN_NODES:-16}}"
# Only 1,024 atoms has a validated shape here (the row, or the literal 16 nodes); any other cell above 128 atoms is refused (see setup/lux-launch-plan.sh).
lux_shape_guard "${CALC_ATOMS}" "${NODES}" 1024 || exit 7   # no plan: the owner's rule for 1,024-atom cells (campaign.yaml resources.dft.workloads has the row)
WALLTIME="${WALLTIME:-${PLAN_WALLTIME:-03:00:00}}"
PARTITION="${PARTITION:-${PLAN_PARTITION:-}}"
NPOOL_EXPORT=""   # a plan npool is forwarded only when the node count is the plan's (the job script requires NPOOL off the 8-node shape)
[[ -n "${NPOOL:-}" || -z "${PLAN_NPOOL}" || "${NODES}" != "${PLAN_NODES}" ]] || NPOOL_EXPORT=",NPOOL=${PLAN_NPOOL}"
# A row with fewer ranks per node than GPUs (250/432 atoms: host RAM) must reach lux_srun_pw.
[[ -n "${RANKS_PER_NODE:-}" || -z "${PLAN_RPN}" || "${NODES}" != "${PLAN_NODES}" ]] || NPOOL_EXPORT="${NPOOL_EXPORT},RANKS_PER_NODE=${PLAN_RPN}"
LOG_DIR="${LOG_DIR:-${OUTPUT_DIR:+${OUTPUT_DIR}/logs}}"
LOG_DIR="${LOG_DIR:-${CALC_DIR}/slurm-logs}"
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
     --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},LUX_DIR=${LUX_DIR},CALC_DIR=${CALC_DIR}${NPOOL_EXPORT}${SITE_EXPORT}"
     "${LUX_DIR}/campaigns/qe-1024/qe_1024_job.sbatch")
if [[ "${SUBMIT:-0}" == "1" ]]; then
  # Budget (two authorities, both active): Max's campaign_agents ledger reserves the node-hours of the signed approvals/dft_1024_scf.yaml
  # (BUDGET_NODE_HOURS; scope name BUDGET_SCOPE, default dft_1024_scf; OUTPUT_DIR = the run directory that holds agents/); Studio's node_hour_cap (AI4S_NODE_HOUR_CAP) is a hard stop inside that same
  # reservation, so the stricter of the two refuses. BUDGET_RESERVED=1 skips it (the caller has already reserved).
  if [[ "${BUDGET_RESERVED:-0}" != 1 ]]; then
    BUDGET_NODE_HOURS="${BUDGET_NODE_HOURS:?set BUDGET_NODE_HOURS to the amount in the signed dft_1024_scf approval}"
    : "${OUTPUT_DIR:?set OUTPUT_DIR to the campaign run directory (the budget ledger lives in OUTPUT_DIR/agents)}"
    # The approval scope is an explicit name (approvals/<scope>.yaml), not a campaign stage: dft_1024_scf is no longer a stage (user decision 2026-12-15).
    BUDGET_SCOPE="${BUDGET_SCOPE:-dft_1024_scf}"
    PYTHONPATH="${LUX_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" "${MATSIM_PY:-${AI4S_PYTHON:-python3}}" -m campaign_agents reserve \
      "${CAMPAIGN_YAML:-${LUX_DIR}/../campaign.yaml}" --output-dir "${OUTPUT_DIR}" --scope "${BUDGET_SCOPE}" --outside-envelope \
      --job "${BUDGET_SCOPE}-${CALC_DIR##*/}" --node-hours "${BUDGET_NODE_HOURS}" \
      || { echo "refusing --submit: budget reservation failed (approval, ledger or Studio node_hour_cap)" >&2; exit 6; }
  fi
  mkdir -p "${LOG_DIR}"   # sbatch does not create the -o/-e directory
  "${CMD[@]}"
else
  echo "DRY RUN (set SUBMIT=1 to submit):"; printf '  %q' "${CMD[@]}"; echo
fi
