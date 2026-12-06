#!/bin/bash
# W-alloy full 1,024-atom QE SCF on OLCF Lux. Lux port of
# deployments/frontier/campaigns/qe-1024/qe_1024_job.sbatch.
#
# NOT YET SUBMITTED. Needs an approved node-hour budget (see
# material_science/models/matsim-agents/recipes/w-alloy-lux/runbook.md). Use campaigns/w-alloy-lux/deployments-lux/launchers/submit-qe-1024-lux.sh.
# Cutoff 180/2160 Ry and k 3x3x3 are the owner's decision (2026-12-05), not conditional on a test run.
#   sbatch --parsable -A <ven136|csc709> -N <nodes> -t <hh:mm:ss> \
#     --export=ALL,PROJECT_ROOT=<engine>,LUX_DIR=<studio deployments-lux>,CALC_DIR=<calc dir> qe_1024_job.sbatch
#
# Env:  PROJECT_ROOT, LUX_DIR, CALC_DIR (dir with the gate-validated pw.in; required)
#       NPOOL  default = nodes/4 (min 1): pools of 4 nodes = 32 GPUs. Default job = 8 nodes, 2 pools of 7 k-points each.
#              NOT one pool per GPU: at 100/1200 Ry the 1,024-atom cell needed very roughly 1.7 TB for the Davidson
#              work arrays per pool (estimate, not measured); 180/2160 Ry has about 2.4x the plane waves, so about
#              4.1 TB per pool. Four nodes per pool (8 x 288 GB x 4 = 9.2 TB) is about 44% of HBM by that estimate;
#              two nodes per pool would be about 88%, too tight. The 3x3x3 mesh has at most 14 irreducible
#              k-points with time reversal only. Wall time at 180/2160 is not measured.
#              Measured at 100/1200 Ry on 8 nodes (probe of 2026-12-04, QE's own estimate): npool 4 x 16 ranks
#              209.5 GB/rank, npool 8 x 8 ranks 338 GB/rank, npool = ranks about 2.6 TB/rank. The OMP=1 probe did
#              not reach SCF iteration 1 in 34 min. Allow about 3.5 TB of wavefunction .save on Lustre.
#       PW_BIN   pw.x (default from setup/lux-qe-env.sh); OMP_NUM_THREADS as exported
#SBATCH -J walloy-qe1024
#SBATCH -p batch
#SBATCH -N 8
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
  # Default: about one pool per four nodes, lowered to the nearest divisor of the rank count
  # (fourteen nodes x 8 GPUs = 112 ranks gives 2 pools, not 3).
  NPOOL=$(( NODES / 4 > 0 ? NODES / 4 : 1 ))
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
