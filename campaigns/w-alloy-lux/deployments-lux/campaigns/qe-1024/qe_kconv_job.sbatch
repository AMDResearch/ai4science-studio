#!/bin/bash
# W-alloy 128-atom k-point convergence test on OLCF Lux (8x MI355X per node). Lux port of
# deployments/frontier/campaigns/qe-1024/qe_kconv_job.sbatch.
#
# NOT YET SUBMITTED ANYWHERE. Submit with the wrapper campaigns/w-alloy-lux/deployments-lux/launchers/submit-qe-kconv-lux.sh
# (which prints the command unless SUBMIT=1). The account is ALWAYS given on the sbatch command line:
#   sbatch --parsable -A <csc709|ven136|lrn130> -N <nodes> -t <hh:mm:ss> \
#     --export=ALL,PROJECT_ROOT=<engine>,LUX_DIR=<studio deployments-lux>,KCONV_DIR=<dir>,MESHES="4" qe_kconv_job.sbatch
#
# Env:  PROJECT_ROOT  engine checkout root; LUX_DIR  Studio deployments-lux dir (both required: Slurm spools a copy of this script)
#       KCONV_DIR     directory made by `scripts/qe_kpoint_convergence.py prepare` (required)
#       MESHES        space-separated mesh list, default "4 6 8" (k4 cheapest). Prefer one job per mesh
#                     with node count sized to the mesh (see the runbook); a mesh whose pw.out is already
#                     a success is skipped, so a resubmit continues where a timeout stopped.
#       NPOOL         k-point pools, default = number of ranks (8 per node, one rank per pool; measured 2026-12-04:
#                     npool 1 on one node needed 24 min for wfcinit and >9 min for SCF iteration 1 with idle GPUs, npool 8: 2 min and ~30 s)
#       PW_BIN        GPU pw.x (default: the pw.x the loaded QE module puts on PATH)
#       OMP_NUM_THREADS  default floor(128 / RANKS_PER_NODE) capped at 16 = 16 at 8 ranks/node (128-atom k4: 8 and 16 threads gave
#                     identical results, 28m/27m vs 65 min at 1; see lux-qe-env.sh). Do NOT set OMP_PLACES/OMP_PROC_BIND.
#       SRUN_CPU_BIND default `cores` when threads > 1, `none` when 1
#       AI4S_TELEMETRY  none (default) | omnistat: per-job telemetry via tools/hpc/telemetry.sh (Omnistat usermode in subshells, step markers,
#                     heartbeat; data under KCONV_DIR/telemetry/<jobid>/). Never changes the srun line, the results or the exit status; a failure
#                     is recorded as a reason. Optional AI4S_TELEMETRY_INTERVAL (seconds, default 10), AI4S_STAGE_ID (default kconv).
# NODES, PARTITION AND WALLTIME COME ONLY FROM THE COMMAND LINE. This script has no #SBATCH -p/-N/-t lines (and never an -A line).
# The wrappers (launchers/submit-*-lux.sh) always pass -N, -t and -p (from the launch plan / site). A hand-run sbatch MUST pass them
# explicitly: `sbatch -A <acct> -p batch -N <n> -t <hh:mm:ss> ...`; without -N Slurm gives 1 node, without -t the partition default limit.
#SBATCH -J walloy-kconv
#SBATCH --gpus-per-node=8
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

set -uo pipefail

PROJECT_ROOT="${PROJECT_ROOT:?export PROJECT_ROOT (engine checkout)}"
LUX_DIR="${LUX_DIR:?export LUX_DIR (Studio campaigns/w-alloy-lux/deployments-lux)}"
KCONV_DIR="${KCONV_DIR:?set KCONV_DIR to the prepared test directory}"
KCONV_DIR="$(CDPATH= cd -P -- "${KCONV_DIR}" && pwd -P)" || { echo "KCONV_DIR not found" >&2; exit 2; }
# shellcheck disable=SC1091
source "${LUX_DIR}/setup/lux-qe-env.sh"
lux_load_qe_modules || exit 2
lux_resolve_pw_bin || exit 2

# Optional telemetry (off unless AI4S_TELEMETRY=omnistat). The stubs keep the job identical when it is off or the helper is missing.
ai4s_telemetry_mark() { :; }; ai4s_telemetry_stop() { :; }
if [[ "${AI4S_TELEMETRY:-none}" == "omnistat" ]]; then
  # shellcheck disable=SC1090
  source "${AI4S_TELEMETRY_HELPER:-${LUX_DIR}/../../../tools/hpc/telemetry.sh}" 2>/dev/null && ai4s_telemetry_start "${AI4S_STAGE_ID:-kconv}" || true
fi

NODES="${SLURM_JOB_NUM_NODES:-1}"
NPOOL="${NPOOL:-$(( NODES * ${RANKS_PER_NODE:-8} ))}"
MESHES="${MESHES:-4 6 8}"
# Tell matsim-agents the pool count of this launch (only `dft write-outcome` reads it, for the sidecar's intended layout). It does NOT change the srun
# line: lux_srun_pw passes -npool explicitly and nothing here reads QE_NPOOL (the engine exports that only into its own pw.x launch environment).
export MATSIM_DFT_NPOOL="${NPOOL}"
echo "[kconv] job=${SLURM_JOB_ID:-none} nodes=${NODES} npool=${NPOOL} meshes='${MESHES}' pw=${PW_BIN}"
echo "[kconv] account/qos are whatever the sbatch command line gave: $(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -oE 'Account=[^ ]+|QOS=[^ ]+' | tr '\n' ' ')"

# Slurm reports COMPLETED whatever pw.x did, and Lux's debug Open MPI exits 134 after a successful
# "JOB DONE". A mesh therefore counts only if pw.out (whole file) has convergence AND JOB DONE.
failed=0
for mesh in ${MESHES}; do
  d="${KCONV_DIR}/k${mesh}"
  [[ -f "${d}/pw.in" ]] || { echo "[kconv] no ${d}/pw.in" >&2; failed=1; continue; }
  if lux_pw_ok "${d}/pw.out"; then
    echo "[kconv] mesh ${mesh} already OK, skipping"
    continue
  fi
  cd "${d}" || exit 2
  sha256sum pw.in > pw.in.sha256
  echo "[kconv] mesh ${mesh} start $(date)"
  ai4s_telemetry_mark "kconv_k${mesh}" start "nodes=${NODES}" "npool=${NPOOL}"
  lux_srun_pw "${NODES}" "${NPOOL}" pw.in pw.out
  rc=$?
  ai4s_telemetry_mark "kconv_k${mesh}" end "rc=${rc}"
  lux_write_outcome "${d}" "${rc}"   # matsim-agents outcome.json beside pw.out; cross-checked by lux_converged, never decides
  if lux_pw_ok pw.out; then
    echo "[kconv] mesh ${mesh} OK (srun exit ${rc}; 134 is expected on Lux) $(date)"
    grep '^!' pw.out | tail -n 1
  else
    echo "[kconv] mesh ${mesh} FAILED (srun exit ${rc}); no converged SCF or no JOB DONE $(date)" >&2
    failed=1
  fi
done
ai4s_telemetry_stop
exit "${failed}"
