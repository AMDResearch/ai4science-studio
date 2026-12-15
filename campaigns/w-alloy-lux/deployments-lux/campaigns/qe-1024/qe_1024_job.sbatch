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
#       NPOOL  default = 4 when NODES is 16 (the owner's rule for every 1,024-atom pw.x run since 2026-12-08, Max: 128 ranks, one per GPU, 4 pools of
#              4 nodes; the wrapper takes 16 nodes and npool 4 from the launch-plan row for 1,024 atoms in campaign.yaml resources.dft.workloads) or 8
#              (npool 4 x 16 ranks, the shape measured at 100/1200 Ry: QE estimate 209.5 GB/rank); any other node count REQUIRES an explicit NPOOL.
#              NOT one pool per GPU: npool = ranks needs ~2.6 TB/rank at 1,024 atoms and npool 8 x 8 ranks 338 GB/rank (both at 100/1200 Ry, 8 nodes; no
#              margin); at 180/2160 Ry (about 2.4x the plane waves) one 4-node pool needs about 4.1 TB by estimate, 44% of its HBM. The 3x3x3 mesh has
#              only 14 irreducible k-points, so npool <= 14. Wall time at 180/2160 on 16 nodes: about 7.7 min per SCF iteration (job 470252, 3 iterations).
#              Allow ~3.5 TB of wavefunction .save on Lustre at the end of the run.
#       QE_CHECKPOINT  0 (default, since 2026-12-07): one plain lux_srun_pw launch. Segment restarts have not been tested with this repo's
#                launch stack on Lux, so they are opt-in.
#                1: run in checkpoint segments with qe_segments.py and config/qe-checkpoint-lux.yaml (engine QE checkpoint
#                module; QE_CHECKPOINT_POLICY overrides the file); each segment launches pw.x through qe_segment_launch.sh (lux_srun_pw).
#                Exit 75 = stopped at the job end with restart state saved: resubmit the same CALC_DIR.
#                Checkpoint mode needs MATSIM_PY (python with matsim_agents deps).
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
  if (( NODES == 8 || NODES == 16 )); then
    NPOOL=4   # 16 nodes: the owner's rule (4 pools of 4 nodes); 8 nodes: the shape measured at 100/1200 Ry (16 ranks/pool, est. 209 GB/rank)
  else
    echo "NPOOL must be set explicitly for NODES=${NODES}: 16 nodes (the owner's rule) or 8 nodes, each with NPOOL=4, are the supported defaults; see runbook 5b" >&2
    exit 2
  fi
fi
# Tell matsim-agents the pool count of this launch (only `dft write-outcome` reads it, for the sidecar's intended layout). It does NOT change the srun
# line: lux_srun_pw passes -npool explicitly and nothing here reads QE_NPOOL (the engine exports that only into its own pw.x launch environment).
export MATSIM_DFT_NPOOL="${NPOOL}"
echo "[qe1024] job=${SLURM_JOB_ID:-none} nodes=${NODES} npool=${NPOOL} calc=${CALC_DIR} $(date)"

cd "${CALC_DIR}" || exit 2
# Checksum of the gate-validated input, taken once: the checkpoint driver adds max_seconds and the restart keys to pw.in per
# segment and puts the original back between segments.
[[ -f pw.in.sha256 ]] || sha256sum pw.in > pw.in.sha256
# QE checkpoint/restart (engine #143/#148), opt-in with QE_CHECKPOINT=1 (untested with this launch stack on Lux): 1 h segments
# relaunched in this job; a stop at the job end exits 75 and resubmitting the same CALC_DIR resumes. Default: pw.x runs once.
if [[ "${QE_CHECKPOINT:-0}" == "1" ]]; then
  POLICY="${QE_CHECKPOINT_POLICY:-${LUX_DIR}/../config/qe-checkpoint-lux.yaml}"
  PY="${MATSIM_PY:-${PROJECT_ROOT}/.venv/bin/python}"
  [[ -x "${PY}" ]] || { echo "[qe1024] REFUSED: checkpoint mode (QE_CHECKPOINT=1) needs the engine python (${PY}; set MATSIM_PY)" >&2; exit 2; }
  [[ -f "${POLICY}" ]] || { echo "[qe1024] REFUSED: checkpoint policy ${POLICY} not found" >&2; exit 2; }
  if [[ -n "${SLURM_JOB_ID:-}" && -z "${SLURM_JOB_END_TIME:-}" ]]; then
    SLURM_JOB_END_TIME="$(date -d "$(squeue -h -j "${SLURM_JOB_ID}" -o %e)" +%s)" \
      && export SLURM_JOB_END_TIME || unset SLURM_JOB_END_TIME
  fi
  PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PY}" "${LUX_DIR}/campaigns/qe-1024/qe_segments.py" --work "${CALC_DIR}" --policy "${POLICY}" \
    -- bash "${LUX_DIR}/campaigns/qe-1024/qe_segment_launch.sh" "${NODES}" "${NPOOL}" pw.in
  rc=$?
  if (( rc == 75 )); then
    echo "[qe1024] STOPPED at the job end with restart state saved; resubmit the same CALC_DIR to resume $(date)"
    exit 75
  fi
  (( rc == 2 )) && { echo "[qe1024] REFUSED by the checkpoint module (see stderr)" >&2; exit 2; }
else
  lux_srun_pw "${NODES}" "${NPOOL}" pw.in pw.out
  rc=$?
fi
lux_write_outcome "${CALC_DIR}" "${rc}"   # matsim-agents outcome.json beside pw.out; cross-checked by lux_converged, never decides
if lux_pw_ok pw.out; then
  echo "[qe1024] OK (srun exit ${rc}; 134 is expected on Lux) $(date)"
  grep '^!' pw.out | tail -n 1
  exit 0
fi
echo "[qe1024] FAILED (srun exit ${rc}): no converged SCF or no JOB DONE; read the whole pw.out" >&2
exit 1
