#!/bin/bash
# W-alloy full 1,024-atom QE SCF on OLCF Lux. Lux port of
# deployments/frontier/campaigns/qe-1024/qe_1024_job.sbatch.
#
# NOT YET SUBMITTED. Run it only after the 128-atom k-point test passed AND a node-hour budget is
# approved (see material_science/models/matsim-agents/recipes/w-alloy-lux/runbook.md). Use campaigns/w-alloy-lux/deployments-lux/launchers/submit-qe-1024-lux.sh.
#   sbatch --parsable -A <csc709|ven136|lrn130> -N <nodes> -t <hh:mm:ss> \
#     --export=ALL,PROJECT_ROOT=<engine>,LUX_DIR=<studio deployments-lux>,CALC_DIR=<calc dir> qe_1024_job.sbatch
#
# Env:  PROJECT_ROOT, LUX_DIR, CALC_DIR (dir with the gate-validated pw.in; required)
#       NPOOL  default = 4 when NODES=8 (the only memory-feasible shape measured: npool 4 x 16 ranks, QE estimate 209.5 GB/rank);
#              any other node count REQUIRES an explicit NPOOL (error otherwise). npool = ranks needs ~2.6 TB/rank at 1,024 atoms
#              and npool 8 x 8 ranks 338 GB/rank (no margin); the 3x3x3 mesh has only 14 irreducible k-points, so npool <= 14.
#              Allow ~3.5 TB of wavefunction .save on Lustre at the end of the run.
#       PW_BIN, OMP_NUM_THREADS, SRUN_CPU_BIND as in qe_kconv_job.sbatch. The OMP default (16) is NOT validated for the
#              1,024-atom cell: the 2026-12-04 probe at OMP=1 did not reach SCF iteration 1 in 34 min on 8 nodes;
#              a 16-thread re-probe is pending approval.
# NODES, PARTITION AND WALLTIME COME ONLY FROM THE COMMAND LINE. This script has no #SBATCH -p/-N/-t lines (and never an -A line).
# The wrappers (launchers/submit-*-lux.sh) always pass -N, -t and -p (from the launch plan / site). A hand-run sbatch MUST pass them
# explicitly: `sbatch -A <acct> -p batch -N <n> -t <hh:mm:ss> ...`; without -N Slurm gives 1 node, without -t the partition default limit.
#SBATCH -J walloy-qe1024
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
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
# A wrong default here wastes node-hours: npool = min(nodes,8) would need 338 GB/rank at 8 nodes (probe 2026-12-04).
if [[ -z "${NPOOL:-}" ]]; then
  if (( NODES == 8 )); then
    NPOOL=4
  else
    echo "NPOOL must be set explicitly for NODES=${NODES}: only 8 nodes with NPOOL=4 (16 ranks/pool, est. 209 GB/rank) is a measured memory-feasible shape; see runbook 5b" >&2
    exit 2
  fi
fi
echo "[qe1024] job=${SLURM_JOB_ID:-none} nodes=${NODES} npool=${NPOOL} calc=${CALC_DIR} $(date)"

cd "${CALC_DIR}" || exit 2
sha256sum pw.in > pw.in.sha256
lux_srun_pw "${NODES}" "${NPOOL}" pw.in pw.out
rc=$?
if lux_pw_ok pw.out; then
  echo "[qe1024] OK (srun exit ${rc}; 134 is expected on Lux) $(date)"
  grep '^!' pw.out | tail -n 1
  exit 0
fi
echo "[qe1024] FAILED (srun exit ${rc}): no converged SCF or no JOB DONE; read the whole pw.out" >&2
exit 1
