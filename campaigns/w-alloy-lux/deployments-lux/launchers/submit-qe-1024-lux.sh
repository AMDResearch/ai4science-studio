#!/bin/bash
# Submit (or, by default, only PRINT) one full 1,024-atom SCF job on Lux.
# usage: [ACCOUNT=<csc709|ven136|lrn130>, default csc709] OUTPUT_DIR=<run dir> BUDGET_NODE_HOURS=<approved amount> CALC_DIR=<dir with pw.in> [NODES=16] [WALLTIME=12:00:00] \
#        [QOS=<name>] [SUBMIT=1] submit-qe-1024-lux.sh
# Requires an approved node-hour budget; see material_science/models/matsim-agents/recipes/w-alloy-lux/runbook.md.
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LUX_DIR="$(CDPATH= cd -P -- "${SCRIPT_DIR}/.." && pwd -P)"   # Studio: campaigns/w-alloy-lux/deployments-lux
PROJECT_ROOT="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout at the campaign pin)}}"
ACCOUNT="${ACCOUNT:-csc709}"   # default csc709 (ven136 Lustre degraded 2026-12); ven136 also allowed
case "${ACCOUNT}" in ven136|csc709|lrn130) ;; *) echo "ACCOUNT must be csc709, ven136 or lrn130, got: ${ACCOUNT}" >&2; exit 2 ;; esac
if [[ -z "${CALC_DIR:-}" && -f "${OUTPUT_DIR:-}/campaign-inputs.tgz" ]]; then
  # generate_inputs wrote the campaign-lux.yaml cells (180/2160 Ry, k 3x3x3); the guide's SCF is the pristine nonmagnetic one
  [[ -f "${OUTPUT_DIR}/campaign-inputs/pristine_nonmagnetic/pw.in" ]] || { mkdir -p "${OUTPUT_DIR}/campaign-inputs" &&
    tar -xzf "${OUTPUT_DIR}/campaign-inputs.tgz" -C "${OUTPUT_DIR}/campaign-inputs" --strip-components=1; }
  CALC_DIR="${OUTPUT_DIR}/campaign-inputs/pristine_nonmagnetic"
fi
CALC_DIR="${CALC_DIR:?set CALC_DIR}"
OUTPUT_DIR="${OUTPUT_DIR:-${LUX_DIR}/../../../walloy-run-$(date +%Y%m%d)}}"
MATSIM_PY="${MATSIM_PY:-${LUX_DIR}/../../../.venv/bin/python}"
CAMPAIGN_YAML="${CAMPAIGN_YAML:-${LUX_DIR}/../campaign.yaml}"
NODES="${SCF_NODES:-16}"   # 1,024-atom SCF: 16 nodes (8 timed out at 2 h, job 467391); ignores the campaign-wide NODES
WALLTIME="${WALLTIME:-03:00:00}"
QOS_ARGS=()
[[ -n "${QOS:-}" ]] && QOS_ARGS=(-q "${QOS}")
CMD=(sbatch --parsable -A "${ACCOUNT}" -p "${PARTITION:-batch}" --gpus-per-node=8 "${QOS_ARGS[@]}" -N "${NODES}" -t "${WALLTIME}"
     --export="ALL,PROJECT_ROOT=${PROJECT_ROOT},LUX_DIR=${LUX_DIR},CALC_DIR=${CALC_DIR},PERF_DIR=${OUTPUT_DIR}/agents/performance/gpu/dft_1024_scf"
     "${LUX_DIR}/../stages/gpu_telemetry_job.sh" "${LUX_DIR}/campaigns/qe-1024/qe_1024_job.sbatch")
if [[ "${SUBMIT:-0}" == "1" ]]; then
  if [[ "${BUDGET_RESERVED:-0}" != 1 ]]; then
    BUDGET_NODE_HOURS="${BUDGET_NODE_HOURS:?set BUDGET_NODE_HOURS to the amount in the signed dft_1024_scf approval}"
    PYTHONPATH="${LUX_DIR}/../../../tools" "${MATSIM_PY}" -m campaign_agents reserve "${CAMPAIGN_YAML}" \
      --output-dir "${OUTPUT_DIR}" --scope dft_1024_scf --outside-envelope \
      --job "dft_1024_scf-${CALC_DIR##*/}" --node-hours "${BUDGET_NODE_HOURS}"
  fi
  "${CMD[@]}"
else
  echo "DRY RUN (set SUBMIT=1 to submit):"; printf '  %q' "${CMD[@]}"; echo
fi
