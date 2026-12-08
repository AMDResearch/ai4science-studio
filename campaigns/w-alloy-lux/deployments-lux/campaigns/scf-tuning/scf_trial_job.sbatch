#!/bin/bash
#SBATCH -J walloy-scf-trial
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 01:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
# One SCF-tuning trial: every TRIAL_DIR/frame-*/pw.in (written by tools/campaign_agents/scf_tuning.py, conv_thr 1e-9
# checked there) run in turn with the Lux GPU pw.x. Submitted by the SCF-tuning agent only with an approval.
# Env: PROJECT_ROOT (engine checkout), LUX_DIR (Studio deployments-lux), TRIAL_DIR, NPOOL (default 8), PW_BIN optional.
set -uo pipefail
PROJECT_ROOT="${PROJECT_ROOT:?export PROJECT_ROOT}"; LUX_DIR="${LUX_DIR:?export LUX_DIR}"; TRIAL_DIR="${TRIAL_DIR:?export TRIAL_DIR}"
# shellcheck disable=SC1091
source "${LUX_DIR}/setup/lux-qe-env.sh"
lux_load_qe_modules || exit 2
lux_resolve_pw_bin || exit 2
status=0
for d in "${TRIAL_DIR}"/frame-*/; do
  grep -qiE '^\s*conv_thr\s*=\s*1(\.0*)?[dDeE]-0*9\s*$' "${d}pw.in" || { echo "${d}pw.in: conv_thr is not 1e-9" >&2; exit 2; }
  ( cd "${d}" && lux_srun_pw "${SLURM_JOB_NUM_NODES:-1}" "${NPOOL:-8}" pw.in pw.out ) || status=1
  lux_pw_ok "${d}pw.out" || echo "$(date) ${d}: not converged"
done
exit "${status}"
