#!/bin/bash
# W-alloy full 1,024-atom QE SCF on OLCF Lux. Lux port of
# deployments/frontier/campaigns/qe-1024/qe_1024_job.sbatch.
#
# NOT YET SUBMITTED. Run it only after the 128-atom k-point test passed AND a node-hour budget is
# approved (see material_science/models/matsim-agents/recipes/w-alloy-lux/runbook.md). Use campaigns/w-alloy-lux/deployments-lux/launchers/submit-qe-1024-lux.sh.
#   sbatch --parsable -A <ven136|csc709> -N <nodes> -t <hh:mm:ss> \
#     --export=ALL,PROJECT_ROOT=<engine>,LUX_DIR=<studio deployments-lux>,CALC_DIR=<calc dir> qe_1024_job.sbatch
#
# Env:  PROJECT_ROOT, LUX_DIR, CALC_DIR (dir with the gate-validated pw.in; required)
#       NPOOL  default = nodes/2 (min 1): pools of 2 nodes = 16 GPUs. Default job = 4 nodes, 2 pools of 7 k-points each
#              (decision 2026-12-04). NOT one pool per GPU: at 100/1200 Ry
#              the 1,024-atom cell needs very roughly 1.7 TB for the Davidson work arrays per pool (estimate, not measured),
#              far above one 288 GB GPU, so each pool must span several GPUs. The 3x3x3 mesh has at most 14 irreducible
#              k-points with time reversal only. Two nodes per pool is about 37% of HBM by that
#              estimate; one node per pool (NPOOL = nodes) would be about 74%, too tight.
#       PW_BIN, OMP_NUM_THREADS as in qe_kconv_job.sbatch
#SBATCH -J walloy-qe1024
#SBATCH -p batch
#SBATCH -N 4
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 12:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

set -uo pipefail

PROJECT_ROOT="${PROJECT_ROOT:?export PROJECT_ROOT (engine checkout)}"
LUX_DIR="${LUX_DIR:?export LUX_DIR (Studio campaigns/w-alloy-lux/deployments-lux)}"
CALC_DIR="${CALC_DIR:?set CALC_DIR to a prepared calculation directory}"
# shellcheck disable=SC1091
source "${LUX_DIR}/setup/lux-qe-env.sh"
lux_load_qe_modules || exit 2
lux_resolve_pw_bin || exit 2

[[ -f "${CALC_DIR}/pw.in" ]] || { echo "no pw.in in ${CALC_DIR}" >&2; exit 2; }
grep -Eq "nat *= *10[0-9]{2}" "${CALC_DIR}/pw.in" || { echo "pw.in is not a full-size cell" >&2; exit 3; }
# The reference k-mesh must not be silently replaced by a smaller test mesh.
grep -Eq '^K_POINTS' "${CALC_DIR}/pw.in" || { echo "pw.in has no K_POINTS card" >&2; exit 3; }

NODES="${SLURM_JOB_NUM_NODES:-1}"
# lux_srun_pw starts NODES * GPUS_PER_NODE ranks; QE needs the pool count to divide them evenly.
RANKS=$(( NODES * ${GPUS_PER_NODE:-8} ))
if [[ -z "${NPOOL:-}" ]]; then
  # Default: about one pool per two nodes, lowered to the nearest divisor of the rank count
  # (seven nodes x 8 GPUs = 56 ranks gives 2 pools, not 3).
  NPOOL=$(( NODES / 2 > 0 ? NODES / 2 : 1 ))
  while (( RANKS % NPOOL != 0 )); do NPOOL=$(( NPOOL - 1 )); done
fi
[[ "${NPOOL}" =~ ^[1-9][0-9]*$ ]] && (( RANKS % NPOOL == 0 )) \
  || { echo "NPOOL=${NPOOL} does not divide the ${RANKS} MPI ranks (${NODES} nodes x ${GPUS_PER_NODE:-8} GPUs)" >&2; exit 2; }
echo "[qe1024] job=${SLURM_JOB_ID:-none} nodes=${NODES} npool=${NPOOL} calc=${CALC_DIR} $(date)"

cd "${CALC_DIR}" || exit 2
sha256sum pw.in > pw.in.sha256
lux_srun_pw "${NODES}" "${NPOOL}" pw.in pw.out
rc=$?
if lux_pw_ok pw.out; then
  echo "[qe1024] OK (srun exit ${rc}; judged from pw.out, any exit code accepted) $(date)"
  grep '^!' pw.out | tail -n 1
  exit 0
fi
echo "[qe1024] FAILED (srun exit ${rc}): no converged SCF or no JOB DONE; read the whole pw.out" >&2
exit 1
