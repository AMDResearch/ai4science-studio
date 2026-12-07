#!/usr/bin/env bash
# S13: first GPU smoke test of the separation plan: ONE k4 128-atom job, 1 node, electron_maxstep=3, through the AI4Science Studio wrapper path.
# NEEDS EXPLICIT APPROVAL EACH TIME (compute): at most 0.2 node-hours (default walltime 00:20:00). Output NEVER inside a git checkout.
#
#   MATSIM_AGENTS_REPO=<checkout at the campaign pin> MATSIM_PY=<python with matsim_agents deps> \
#     [ACCOUNT=csc709] [SMOKE_DIR=/lustre/orion/csc709/scratch/$USER/walloy-run-<date>/smoke-k4] \
#     tools/regress/smoke_k4.sh prepare|submit|compare [JOBID]
#
#   prepare : generate the k4 input at the pin (prepare-walloy-lux.sh kconv, AI4S_SCF_PROFILE from campaign.yaml, node-local pseudo copy),
#             then make a THROW-AWAY copy with `sed` setting electron_maxstep=3 (a documented hand edit; the copy is "not a result").
#   submit  : ACCOUNT=csc709 NODES=1 WALLTIME=00:20:00 SUBMIT=1 submit-qe-kconv-lux.sh with MESHES=4. NODES=1 is set EXPLICITLY (the validated k4 shape
#             is 1 node); `campaign_launch.sh` does not forward the campaign allocation_nodes (8) to wrapper stages (it still forwards the stage WALLTIME), so the plan row gives 1 node too.
#             Defaults of lux-qe-env.sh apply (OMP 16 with cores binding at 128 atoms, npool 8, 8 ranks).
#   compare : smoke_compare.py of the job's pw.out against the validated 2026-12-04 k4 pw.out (tolerance 1e-4 Ry on iteration 1).
#             With a JOBID it also reads State/ExitCode from sacct. The 3-iteration probe is EXPECTED to end FAILED, exit 1:0, after `JOB DONE`
#             and "convergence NOT achieved" (corrected S13 criterion, 2026-12-06; job 465058 was bit-identical to the validated run).
# The pass criteria, abort rules (any error, 5 minutes of idle GPUs, 20 minutes wall: scancel your own job) and the rerun rule (do not rerun
# on failure: report) are in the plan (SEPARATION-PLAN section 2, S13).
set -euo pipefail
HERE="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(CDPATH= cd -P -- "${HERE}/../.." && pwd -P)"
LAUNCH="${ROOT}/campaigns/w-alloy-lux/deployments-lux/launchers"
: "${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (checkout at the campaign pin)}" "${MATSIM_PY:?set MATSIM_PY}"
SMOKE_DIR="${SMOKE_DIR:-/lustre/orion/csc709/scratch/${USER}/walloy-run-$(date +%F)/smoke-k4}"
case "${SMOKE_DIR}" in "${ROOT}"/*) echo "SMOKE_DIR must not be inside the git checkout" >&2; exit 2 ;; esac
REF="${REF_K4_PWOUT:-/lustre/orion/csc709/scratch/ashwinaji/walloy-run-2026-12-04/kconv-lux/k4/pw.out}"
campaign_value() { "${AI4S_PYTHON:-python3}" - "$1" <<'PY'
import sys, yaml
d = yaml.safe_load(open("campaigns/w-alloy-lux/campaign.yaml"))
print(d["engine"][sys.argv[1]])
PY
}
case "${1:?prepare|submit|compare}" in
  prepare)
    mkdir -p "${SMOKE_DIR}"
    PROFILE="$(cd "${ROOT}" && campaign_value scf_profile)"
    PSEUDO="${MATSIM_PSEUDO_DIR:-/lustre/orion/csc709/proj-shared/ashwinaji/ai4science/matsim-eval/pslibrary-1.0.0-pbe-paw}"
    AI4S_SCF_PROFILE="${PROFILE}" MATSIM_PSEUDO_DIR="${PSEUDO}" PREP_LOCAL=1 MATSIM_AGENTS_REPO="${MATSIM_AGENTS_REPO}" \
      "${LAUNCH}/prepare-walloy-lux.sh" kconv "${SMOKE_DIR}/generated"
    # prepare-walloy-lux.sh with PREP_LOCAL=1 leaves a tarball (generation is on node-local /tmp)
    mkdir -p "${SMOKE_DIR}/generated" && tar -xzf "${SMOKE_DIR}/generated.tgz" -C "${SMOKE_DIR}/generated" --strip-components=1
    mkdir -p "${SMOKE_DIR}/kconv-maxstep3/k4"
    sed 's/^\( *electron_maxstep *= *\)[0-9]*/\13/' "${SMOKE_DIR}/generated/k4/pw.in" > "${SMOKE_DIR}/kconv-maxstep3/k4/pw.in"
    echo "NOT A RESULT: throw-away copy of the k4 input with electron_maxstep=3 (hand edit by sed), for the S13 smoke test only." > "${SMOKE_DIR}/kconv-maxstep3/NOT-A-RESULT.txt"
    diff "${SMOKE_DIR}/generated/k4/pw.in" "${SMOKE_DIR}/kconv-maxstep3/k4/pw.in" || true
    ;;
  submit)
    # AI4S_PYTHON makes the wrapper read the launch plan (site partition -> -p; the 128-atom k4 row declares 1 node, npool 8). Slurm logs go to
    # ${KCONV_DIR}/slurm-logs, i.e. inside SMOKE_DIR, not the repo worktree.
    ACCOUNT="${ACCOUNT:-csc709}" NODES=1 WALLTIME="${WALLTIME:-00:20:00}" MESHES=4 SUBMIT=1 AI4S_PYTHON="${AI4S_PYTHON:-${MATSIM_PY}}" \
      KCONV_DIR="${SMOKE_DIR}/kconv-maxstep3" PROJECT_ROOT="${MATSIM_AGENTS_REPO}" "${LAUNCH}/submit-qe-kconv-lux.sh"
    ;;
  compare)
    STATE_ARGS=()
    if [ -n "${2:-}" ]; then
      ROW="$(sacct -j "$2" -X -n -P -o State,ExitCode | head -n1)"
      STATE_ARGS=(--state "${ROW%%|*}" --exit "${ROW##*|}")
    fi
    if [ -n "${2:-}" ]; then   # S4 golden: the srun argv recorded by Slurm for step 0 (sacct SubmitLine of the step that runs lux-gpu-bind: step 0, or step 1 when telemetry's omnistat-rms-env srun is step 0), paths masked
      GOT="$(sacct -j "$2" -P -n -o SubmitLine%2000 | grep -F 'lux-gpu-bind' | sed -E 's# [^ ]*/lux-gpu-bind\.sh # <BIND> #; s# [^ ]*/pw\.x # <PW> #' | head -n1)"
      WANT="srun -N 1 --ntasks-per-node=8 -c 16 --mem=0 --cpu-bind=cores --mpi=pmix <BIND> <PW> -npool 8 -i pw.in"
      if [ "${GOT}" = "${WANT}" ]; then echo "PASS  srun argv equals the S4 golden (kconv-k4-1node-omp16)"; else echo "FAIL  srun argv: ${GOT}"; fi
    fi
    "${AI4S_PYTHON:-python3}" "${HERE}/smoke_compare.py" "${SMOKE_DIR}/kconv-maxstep3/k4/pw.out" "${REF}" --err "${SMOKE_DIR}/kconv-maxstep3/k4/pw.err" "${STATE_ARGS[@]}"
    ;;
  *) echo "usage: smoke_k4.sh prepare|submit|compare [JOBID]" >&2; exit 2 ;;
esac
