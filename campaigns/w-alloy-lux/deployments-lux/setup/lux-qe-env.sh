#!/bin/bash
# Source me (do not execute). Helpers for GPU pw.x on OLCF Lux (AMD MI355X / gfx950, 8 GPUs and
# 128 CPUs per node, Slurm, plain Lmod: no Cray PE).
#
# Uses the Lux QE GPU stack of the matsim-agents checkout at the campaign pin (ORNL/matsim-agents
# #107-#115, docs/quantum-espresso-lux.md): the GPU pw.x built by deployments/lux/setup/build-qe-gpu-lux.sh
# and its launcher deployments/lux/launchers/run-pw-gpu-lux.sh. The launcher loads the toolchain itself
# (module reset, then rocm, amd-llvm, openmpi, amdfftw, amdblis, amdlibflame), runs one MPI rank per GPU
# with OMP_TARGET_OFFLOAD=MANDATORY, and takes k-point pools as `-nk`. The earlier qe/develop_omp5_76omp-lux-tuned
# module and its qe-gpu-bind wrapper are no longer used.
#
# Needs PROJECT_ROOT (the matsim-agents checkout at the pin) or an explicit LUX_QE_LAUNCHER and PW_BIN.
#
# Provides: lux_load_qe_modules, lux_resolve_pw_bin, lux_pw_ok, lux_srun_pw

# Name kept for the callers. Nothing is module-loaded here: the launcher does that inside the job.
# This only locates the launcher and keeps the caller's Python environment out of pw.x.
lux_load_qe_modules() {
  LUX_QE_LAUNCHER="${LUX_QE_LAUNCHER:-${PROJECT_ROOT:+${PROJECT_ROOT}/deployments/lux/launchers/run-pw-gpu-lux.sh}}"
  [[ -n "${LUX_QE_LAUNCHER}" && -f "${LUX_QE_LAUNCHER}" ]] || {
    echo "Lux QE launcher not found (LUX_QE_LAUNCHER='${LUX_QE_LAUNCHER:-}'): set PROJECT_ROOT to the matsim-agents checkout at the pin" >&2
    return 2
  }
  export LUX_QE_LAUNCHER
  # Variables from a Python venv or container shell would perturb pw.x.
  unset LD_PRELOAD PYTHONPATH || true
}

# PW_BIN: explicit env wins; otherwise the GPU pw.x the matsim-agents build script installs
# (QE_PREFIX defaults to <PROJECT_ROOT>/external/quantum-espresso/lux, as in the launcher).
lux_resolve_pw_bin() {
  local prefix="${QE_PREFIX:-${PROJECT_ROOT:+${PROJECT_ROOT}/external/quantum-espresso/lux}}"
  PW_BIN="${PW_BIN:-${prefix:+${prefix}/install-gpu/bin/pw.x}}"
  [[ -n "${PW_BIN}" && -x "${PW_BIN}" ]] || {
    echo "pw.x not found: build it with deployments/lux/setup/build-qe-gpu-lux.sh or set PW_BIN (PW_BIN='${PW_BIN:-}')" >&2
    return 2
  }
  export PW_BIN
}

# Success is decided from the OUTPUT, never from the exit code: the old Lux Open MPI 5.0.10 debug
# build exited 134 from MPI_Finalize after "JOB DONE." (the new QE stack has exited 0 in all validated jobs). grep reads the whole file
# (a QE output keeps its status lines far from the tail, so never `tail` it).
# usage: lux_pw_ok pw.out   -> 0 only if SCF converged AND JOB DONE and no failure marker
lux_pw_ok() {
  local f="$1"
  [[ -s "${f}" ]] || return 1
  grep -q 'convergence has been achieved' "${f}" || return 1
  grep -q 'JOB DONE' "${f}" || return 1
  if grep -qE 'convergence NOT achieved|Error in routine|%%%%%%%%%%' "${f}"; then
    return 1
  fi
  return 0
}

# usage: lux_srun_pw <nnodes> <npool> <input> <output> [extra pw.x args]
# Runs the matsim-agents launcher inside the current allocation: one MPI rank per GPU (GPUS_PER_NODE,
# default 8), OMP_NUM_THREADS=1 and OMP_TARGET_OFFLOAD=MANDATORY unless you set them, and `-nk <npool>`.
# Prefer pools (npool = ranks) when one rank's GPU can hold a whole pool: plane-wave parallelism across ranks is
# slow without GPU-aware MPI (docs/quantum-espresso-lux.md). Large cells (the 1,024-atom SCF) cannot, and need
# several ranks per pool. The launcher uses the whole
# allocation, so <nnodes> must equal SLURM_JOB_NUM_NODES.
# The launcher's banner goes to <output> ahead of pw.x's own output; pw.x's stderr goes to <output>.err.
# Returns the launcher's exit code (treat as informational; callers must use lux_pw_ok).
lux_srun_pw() {
  local nodes="$1" npool="$2" input="$3" output="$4"
  shift 4
  [[ -n "${LUX_QE_LAUNCHER:-}" ]] || { echo "lux_srun_pw: call lux_load_qe_modules first" >&2; return 2; }
  [[ "${nodes}" == "${SLURM_JOB_NUM_NODES:-${nodes}}" ]] || {
    echo "lux_srun_pw: the launcher uses the whole allocation (${SLURM_JOB_NUM_NODES} nodes), not ${nodes}" >&2
    return 2
  }
  GPUS_PER_NODE="${GPUS_PER_NODE:-8}" PW_BIN="${PW_BIN}" \
    bash "${LUX_QE_LAUNCHER}" "${input}" -nk "${npool}" "$@" > "${output}" 2> "${output%.out}.err"
}
