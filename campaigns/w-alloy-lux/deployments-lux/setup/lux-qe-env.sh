#!/bin/bash
# Source me (do not execute). Module stack and helpers for GPU pw.x on OLCF Lux
# (AMD MI355X / gfx950, 8 GPUs and 128 CPUs per node, Slurm, plain Lmod: no Cray PE).
#
# Mirrors the module chain of the E3-QE Lux wrapper (_qe-step-lux.sh on branch
# feature/lux-qe-preset). Every module name is overridable; confirm with `module avail`
# before the first submission (see material_science/models/matsim-agents/recipes/w-alloy-lux/runbook.md, "Checklist").
#
# Provides: lux_load_qe_modules, lux_resolve_pw_bin, lux_pw_ok, lux_srun_pw

lux_load_qe_modules() {
  if ! command -v module >/dev/null 2>&1 && [[ -f /usr/share/lmod/lmod/init/bash ]]; then
    # shellcheck disable=SC1091
    source /usr/share/lmod/lmod/init/bash
  fi
  module load "${ROCM_MODULE:-rocm/7.2.4}"
  module load "${AMD_LLVM_MODULE:-amd-llvm/7.2.4}"
  module load "${OPENMPI_MODULE:-openmpi/5.0.10}"
  module load "${UCX_MODULE:-ucx/1.22.0}"
  module load "${UCC_MODULE:-ucc/1.8.0}"
  module load "${QE_MODULE:-qe/develop_omp5_76omp-lux-tuned}"
  command -v qe-gpu-bind >/dev/null 2>&1 || {
    echo "qe-gpu-bind not on PATH after loading ${QE_MODULE:-qe/develop_omp5_76omp-lux-tuned}" >&2
    return 2
  }
  # Variables from a Python venv or container shell would perturb pw.x.
  unset LD_PRELOAD PYTHONPATH || true
}

# PW_BIN: explicit env wins; otherwise the module's own pw.x (QE76_ROOT is set by the module).
lux_resolve_pw_bin() {
  PW_BIN="${PW_BIN:-${QE76_ROOT:+${QE76_ROOT}/bin/pw.x}}"
  [[ -n "${PW_BIN}" && -x "${PW_BIN}" ]] || {
    echo "pw.x not found: set PW_BIN to the GPU pw.x of the QE module (PW_BIN='${PW_BIN:-}')" >&2
    return 2
  }
  export PW_BIN
}

# Success is decided from the OUTPUT, never from the exit code: Lux's Open MPI 5.0.10 is a debug
# build that exits 134 from MPI_Finalize after printing "JOB DONE.". grep reads the whole file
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
# One MPI rank per GPU (8/node); qe-gpu-bind owns GPU binding (do NOT add --gpu-bind or
# --gpus-per-node here: bare pw.x under this module measured 593 s vs 43 s with the wrapper).
# --cpu-bind=none and --mpi=pmix are the flags validated on Lux for 1- and 2-node runs.
# Returns pw.x's real exit code (expect 134 on success, so callers must use lux_pw_ok).
lux_srun_pw() {
  local nodes="$1" npool="$2" input="$3" output="$4"
  shift 4
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"   # 128 CPUs / 8 ranks; verify vs. a pilot pw.out
  export OMP_PLACES="${OMP_PLACES:-cores}"
  export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
  export OMP_TARGET_OFFLOAD="${OMP_TARGET_OFFLOAD:-DEFAULT}"
  export OMP_STACKSIZE="${OMP_STACKSIZE:-512M}"
  export QE76_GPUS_PER_NODE="${QE76_GPUS_PER_NODE:-8}"
  srun -N "${nodes}" --ntasks-per-node="${RANKS_PER_NODE:-8}" -c "${OMP_NUM_THREADS}" \
    --cpu-bind=none --mpi=pmix \
    qe-gpu-bind "${PW_BIN}" -npool "${npool}" -i "${input}" "$@" > "${output}" 2> "${output%.out}.err"
}
