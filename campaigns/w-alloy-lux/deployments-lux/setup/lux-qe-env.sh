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
  command -v pw.x >/dev/null 2>&1 || [[ -n "${PW_BIN:-}" ]] || {
    echo "pw.x not found after loading ${QE_MODULE:-qe/develop_omp5_76omp-lux-tuned}; set PW_BIN" >&2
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
# One MPI rank per GPU (8/node). GPU binding is done by lux-gpu-bind.sh (ROCR_VISIBLE_DEVICES = local rank);
# the shared `qe-gpu-bind` has been a no-op since 2026-11-20, so it is no longer used.
# Launch settings validated 2026-12-04 (KNOWLEDGE-BASE.md 2.1), phosphorene f0000, energy exact, 8-18 s:
#   - OMP_NUM_THREADS=1 and OMP_PLACES / OMP_PROC_BIND UNSET. Setting them (or leaving OMP_NUM_THREADS
#     unset) made 4-rank pw.x 9-12x slower; this was the multi-rank "regression".
#   - OMPI_MCA_coll_ucc_enable=0. With UCC on, 16 ranks on one node hang at 0 SCF iterations.
#   - --mpi=pmix and --cpu-bind=none; mpirun gives the same speed at 4 ranks but fails on 2 nodes.
# Validated with Robin Knauer's module (qe/develop_omp5_76omp-rocm7.14.0-shared) and a 4-rank run of the
# lux-tuned module; 8 ranks on 8 GPUs with lux-tuned is not yet run. Check the first SCF iteration time.
# Returns pw.x's real exit code (expect 134 on success, so callers must use lux_pw_ok).
lux_srun_pw() {
  local nodes="$1" npool="$2" input="$3" output="$4"
  shift 4
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
  unset OMP_PLACES OMP_PROC_BIND
  export OMP_TARGET_OFFLOAD="${OMP_TARGET_OFFLOAD:-MANDATORY}"   # fail loudly instead of silently running on CPU
  export OMPI_MCA_coll_ucc_enable="${OMPI_MCA_coll_ucc_enable:-0}"
  export LIBOMPTARGET_AMDGPU_MAX_ASYNC_COPY_BYTES="${LIBOMPTARGET_AMDGPU_MAX_ASYNC_COPY_BYTES:-0}"   # per Robin's module
  export HSA_XNACK="${HSA_XNACK:-0}"
  local here
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  srun -N "${nodes}" --ntasks-per-node="${RANKS_PER_NODE:-8}" -c "${OMP_NUM_THREADS}" \
    --cpu-bind=none --mpi=pmix \
    "${here}/lux-gpu-bind.sh" "${PW_BIN}" -npool "${npool}" -i "${input}" "$@" > "${output}" 2> "${output%.out}.err"
}
