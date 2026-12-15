#!/bin/bash
# Source me (do not execute). Module stack and helpers for GPU pw.x on OLCF Lux
# (AMD MI355X / gfx950, 8 GPUs and 128 CPUs per node, Slurm, plain Lmod: no Cray PE).
#
# Mirrors the module chain of the E3-QE Lux wrapper (_qe-step-lux.sh on branch
# feature/lux-qe-preset). Every module name is overridable; confirm with `module avail`
# before the first submission (see material_science/models/matsim-agents/recipes/w-alloy-lux/runbook.md, "Checklist").
#
# Provides: lux_load_qe_modules, lux_resolve_pw_bin, lux_job_ok, lux_converged, lux_pw_ok, lux_write_outcome, lux_srun_pw
#
# Site values (A8). When LUX_SITE_VALUES points at a readable file rendered by
#   python -m ai4s_validate.campaign_render <campaign.yaml> site-launch --out <file>
# (the submit wrappers render it into the Slurm log directory and pass it with --export), the module list, the launch env, the
# unset list, the srun flags, the step memory, ranks per node, the OMP cap and the cpu-bind choice come from sites/lux.yaml
# (`modules`, `launch`, `memory`). With the variable unset or the file unreadable every value below falls back to the literal
# in this file, which equals sites/lux.yaml (test_site_launch_matches_script.py). Plain text records: no Python on the compute node.
# Built-in module list (equals sites/lux.yaml `modules`; test_site_launch_matches_script.py keeps them honest), used when no site values are given.
_LUX_BUILTIN_MODULES=(ROCM_MODULE=rocm/7.2.4 AMD_LLVM_MODULE=amd-llvm/7.2.4 OPENMPI_MODULE=openmpi/5.0.10 UCX_MODULE=ucx/1.22.0
                      UCC_MODULE=ucc/1.8.0 QE_MODULE=qe/develop_omp5_76omp-lux-tuned)
_LUX_SITE_MODULES=()   # "ENV_NAME=default" in load order
_LUX_SITE_ENV=()       # "NAME=value"
_LUX_SITE_UNSET=()
_LUX_SITE_SRUN_FLAGS=()
_LUX_SITE_SRUN_MEM="" _LUX_SITE_RPN="" _LUX_SITE_MAX_OMP="" _LUX_SITE_BIND_MULTI="" _LUX_SITE_BIND_SINGLE=""
lux_site_values_load() {
  _LUX_SITE_MODULES=() _LUX_SITE_ENV=() _LUX_SITE_UNSET=() _LUX_SITE_SRUN_FLAGS=()
  _LUX_SITE_SRUN_MEM="" _LUX_SITE_RPN="" _LUX_SITE_MAX_OMP="" _LUX_SITE_BIND_MULTI="" _LUX_SITE_BIND_SINGLE=""
  local f="${LUX_SITE_VALUES:-}" kind a b
  [[ -n "${f}" ]] || return 0
  if [[ ! -r "${f}" ]]; then echo "lux-qe-env: LUX_SITE_VALUES=${f} not readable; using built-in defaults" >&2; return 0; fi
  while IFS=$'\t' read -r kind a b; do
    case "${kind}" in
      module) _LUX_SITE_MODULES+=("${a}=${b}") ;;
      env) _LUX_SITE_ENV+=("${a}=${b}") ;;
      unset) _LUX_SITE_UNSET+=("${a}") ;;
      srun_flag) _LUX_SITE_SRUN_FLAGS+=("${a}") ;;
      scalar)
        case "${a}" in
          srun_mem) _LUX_SITE_SRUN_MEM="${b}" ;;
          ranks_per_node) _LUX_SITE_RPN="${b}" ;;
          max_omp_threads) _LUX_SITE_MAX_OMP="${b}" ;;
          cpu_bind_multi_thread) _LUX_SITE_BIND_MULTI="${b}" ;;
          cpu_bind_single_thread) _LUX_SITE_BIND_SINGLE="${b}" ;;
        esac ;;
    esac
  done < "${f}"
}
lux_site_values_load
# usage: _lux_site_env NAME FALLBACK -> the site value of NAME, else FALLBACK
_lux_site_env() {
  local e
  for e in "${_LUX_SITE_ENV[@]}"; do [[ "${e%%=*}" != "$1" ]] || { printf '%s' "${e#*=}"; return 0; }; done
  printf '%s' "$2"
}

lux_load_qe_modules() {
  if ! command -v module >/dev/null 2>&1 && [[ -f /usr/share/lmod/lmod/init/bash ]]; then
    # shellcheck disable=SC1091
    source /usr/share/lmod/lmod/init/bash
  fi
  local mods=("${_LUX_SITE_MODULES[@]}") m name dflt
  (( ${#mods[@]} > 0 )) || mods=("${_LUX_BUILTIN_MODULES[@]}")
  for m in "${mods[@]}"; do
    name="${m%%=*}" dflt="${m#*=}"
    module load "${!name:-${dflt}}"   # the environment variable named in sites/lux.yaml still overrides the default
  done
  command -v pw.x >/dev/null 2>&1 || [[ -n "${PW_BIN:-}" ]] || {
    echo "pw.x not found after loading the QE module (${QE_MODULE:-qe/develop_omp5_76omp-lux-tuned}); set PW_BIN" >&2
    return 2
  }
  # Variables from a Python venv or container shell would perturb pw.x.
  unset LD_PRELOAD PYTHONPATH || true
}

# PW_BIN: explicit env wins; otherwise the pw.x the loaded QE module put on PATH.
# 2026-12-04: neither qe/develop_omp5_76omp-lux-tuned nor Robin Knauer's rocm7.14.0-shared module sets QE76_ROOT
# (hers sets QE_ROOT = its bin dir), so the old QE76_ROOT lookup failed with "pw.x not found" on a real job.
lux_resolve_pw_bin() {
  PW_BIN="${PW_BIN:-${QE76_ROOT:+${QE76_ROOT}/bin/pw.x}}"
  [[ -n "${PW_BIN}" ]] || PW_BIN="$(command -v pw.x || true)"
  [[ -n "${PW_BIN}" && -x "${PW_BIN}" ]] || {
    echo "pw.x not found: set PW_BIN to the GPU pw.x of the QE module (PW_BIN='${PW_BIN:-}')" >&2
    return 2
  }
  export PW_BIN
}

# Success is decided from the OUTPUT, never from the exit code: Lux's Open MPI 5.0.10 is a debug
# build that exits 134 from MPI_Finalize after printing "JOB DONE.". grep reads the whole file
# (a QE output keeps its status lines far from the tail, so never `tail` it).
# The verdict is split in two so callers (and later the engine's outcome record) can tell WHY a run failed:
#   lux_job_ok     process health: output exists, `JOB DONE` was printed, no QE error marker.
#   lux_converged  convergence: `convergence has been achieved` and no `convergence NOT achieved`.
#   lux_pw_ok      both (the original verdict; callers keep using it).
# usage: lux_job_ok pw.out / lux_converged pw.out / lux_pw_ok pw.out   -> 0 only if the property holds
lux_job_ok() {
  local f="$1"
  [[ -s "${f}" ]] || return 1
  grep -q 'JOB DONE' "${f}" || return 1
  if grep -qE 'Error in routine|%%%%%%%%%%' "${f}"; then
    return 1
  fi
  return 0
}

# matsim-agents writes outcome.json next to pw.out (`matsim-agents dft write-outcome <calc_dir>`, since pin 966ea41b, now 052a62a; see lux_write_outcome).
# lux_converged READS it when it sits beside the file it is given and compares its `scf_converged` with the grep verdict:
#   absent (or no scf_converged field): the grep verdict, silently;   present and equal: the grep verdict;
#   present and different: ONE LINE `LUX-VERDICT-MISMATCH ...` on stderr, and the grep verdict STILL stands (X3, one cycle: logged, never failing).
# AI4S_OUTCOME_CROSSCHECK=0 turns the comparison off. No Python on the compute node: the field is read with sed.
_lux_outcome_scf_converged() {  # prints true|false, or nothing when the file or the field is missing
  [[ -r "$1" ]] || return 0
  sed -n 's/^[[:space:]]*"scf_converged"[[:space:]]*:[[:space:]]*\(true\|false\)[[:space:]]*,\{0,1\}[[:space:]]*$/\1/p' "$1" | head -n 1
}
_lux_converged_grep() {
  local f="$1"
  [[ -s "${f}" ]] || return 1
  grep -q 'convergence has been achieved' "${f}" || return 1
  if grep -q 'convergence NOT achieved' "${f}"; then
    return 1
  fi
  return 0
}
lux_converged() {
  local f="$1" legacy=0 oc eng
  _lux_converged_grep "${f}" || legacy=1
  if [[ "${AI4S_OUTCOME_CROSSCHECK:-1}" != 0 ]]; then
    oc="$(dirname -- "${f}")/outcome.json"
    eng="$(_lux_outcome_scf_converged "${oc}")"
    if [[ -n "${eng}" ]] && { { [[ "${eng}" == true ]] && (( legacy == 1 )); } || { [[ "${eng}" == false ]] && (( legacy == 0 )); }; }; then
      echo "LUX-VERDICT-MISMATCH ${f}: pw.out grep says converged=$( (( legacy == 0 )) && echo yes || echo no), outcome.json scf_converged=${eng}; keeping the grep verdict (matsim-agents outcome.json is cross-checked only, X3)" >&2
    fi
  fi
  return "${legacy}"
}

# lux_write_outcome <calc_dir> [<srun exit code>]: after the job, ask matsim-agents to write outcome.json next to pw.out
# (`matsim-agents dft write-outcome`, pin 052a62a). Needs MATSIM_PY (a python the COMPUTE node can run: a shared-filesystem venv, not a login-node /tmp one) and PROJECT_ROOT (the engine checkout); always returns 0: a missing
# python, an engine without the command or any failure only prints a line, and the grep verdict stands. AI4S_WRITE_OUTCOME=0 skips it.
lux_write_outcome() {
  local d="$1" rc="${2:-}" py="${MATSIM_PY:-}" root="${PROJECT_ROOT:-}"
  [[ "${AI4S_WRITE_OUTCOME:-1}" != 0 ]] || return 0
  if [[ -z "${py}" || ! -x "${py}" || -z "${root}" ]]; then
    echo "lux_write_outcome: MATSIM_PY/PROJECT_ROOT not usable; no outcome.json for ${d} (the grep verdict stands)" >&2
    return 0
  fi
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${root}/src${PYTHONPATH:+:${PYTHONPATH}}" "${py}" -c 'from matsim_agents.cli import app; app()' \
    dft write-outcome "${d}" ${rc:+--return-code "${rc}"} >/dev/null 2>&1 \
    || echo "lux_write_outcome: dft write-outcome failed for ${d} (tolerated; the grep verdict stands)" >&2
  return 0
}

# 0 only if SCF converged AND JOB DONE and no failure marker
lux_pw_ok() {
  lux_job_ok "$1" && lux_converged "$1"
}

# usage: lux_srun_pw <nnodes> <npool> <input> <output|-> [extra pw.x args]   (output "-": no redirect)
# One MPI rank per GPU (8/node). GPU binding is done by lux-gpu-bind.sh (ROCR_VISIBLE_DEVICES = local rank);
# the shared `qe-gpu-bind` has been a no-op since 2026-11-20, so it is no longer used.
# Launch settings validated 2026-12-04 (KNOWLEDGE-BASE.md 2.1), phosphorene f0000, energy exact, 8-18 s:
#   - OMP_PLACES / OMP_PROC_BIND UNSET, always. Setting them (or leaving OMP_NUM_THREADS unset) made 4-rank pw.x
#     9-12x slower; this was the multi-rank "regression".
#   - OMPI_MCA_coll_ucc_enable=0. With UCC on, 16 ranks on one node hang at 0 SCF iterations.
#   - --mpi=pmix; mpirun gives the same speed at 4 ranks but fails on 2 nodes.
# Threads and binding (2026-12-04, W-alloy 128 atoms, k4, 1 node, 8 ranks, npool 8, QE-LAUNCH-FIX.md):
#   OMP_NUM_THREADS=1 (baseline) 65 min -> 8 threads 28m19s -> 16 threads 26m34s PWSCF wall; energy, forces, pressure and
#   iteration count identical. The host-side force/stress tail drops from 37 min to 8-10 min. Threads > 1 need
#   `srun -c <threads> --cpu-bind=cores` so each rank gets its own block of cores (with `none` every rank's mask is the whole step
#   and the threads float over the same CPUs). Each configuration ran ONCE; the effect was not isolated from the binding change.
#   - OMP_NUM_THREADS default (explicit env wins): floor(cores_per_node / RANKS_PER_NODE), cores_per_node from SLURM_CPUS_ON_NODE
#     or 128, capped at 16 (8 ranks x 16 = a whole 128-core node). This is the W-alloy default; it is NOT validated for the
#     1,024-atom cell (its stall is in MPI FFT scatter, which threads may not help) nor for other cases. Phosphorene-size cases
#     were validated at OMP_NUM_THREADS=1 and are fine there: export OMP_NUM_THREADS=1 for them.
#   - SRUN_CPU_BIND: explicit env wins; otherwise `cores` when OMP_NUM_THREADS > 1 and `none` when it is 1 (the phosphorene recipe).
# Validated with Robin Knauer's module (qe/develop_omp5_76omp-rocm7.14.0-shared) and a 4-rank run of the
# lux-tuned module; 8 ranks on 8 GPUs with lux-tuned is not yet run. Check the first SCF iteration time.
# Returns pw.x's real exit code (expect 134 on success, so callers must use lux_pw_ok).
lux_srun_pw() {
  local nodes="$1" npool="$2" input="$3" output="$4"
  shift 4
  # Size guard (job side, for jobs submitted by hand past the wrappers): a cell above 128 atoms on 1 node is the fixed shape that runs out of host
  # memory (250 atoms) or overflows a 32-bit record (432 atoms); refuse it (rc 7) before srun. See setup/lux-launch-plan.sh.
  local _nat _here
  _here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  if [[ -r "${input}" && -r "${_here}/lux-launch-plan.sh" ]]; then
    # shellcheck disable=SC1091
    source "${_here}/lux-launch-plan.sh"
    _nat="$(lux_input_atoms "${input}")"
    PLAN_ROW_FOUND="" PLAN_FIXED_MAX="" lux_shape_guard "${_nat:-0}" "${nodes}" "${_nat:-0}" || return 7
  fi
  local rpn="${RANKS_PER_NODE:-${_LUX_SITE_RPN:-8}}" cores="${SLURM_CPUS_ON_NODE:-128}" dflt
  dflt=$(( cores / (rpn > 0 ? rpn : 1) ))
  local cap="${_LUX_SITE_MAX_OMP:-16}"
  (( dflt > cap )) && dflt="${cap}"
  (( dflt < 1 )) && dflt=1
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${dflt}}"
  local cpu_bind="${SRUN_CPU_BIND:-}"
  if [[ -z "${cpu_bind}" ]]; then
    if (( OMP_NUM_THREADS > 1 )); then cpu_bind="${_LUX_SITE_BIND_MULTI:-cores}"; else cpu_bind="${_LUX_SITE_BIND_SINGLE:-none}"; fi
  fi
  if (( ${#_LUX_SITE_UNSET[@]} > 0 )); then unset "${_LUX_SITE_UNSET[@]}"; else unset OMP_PLACES OMP_PROC_BIND; fi
  export OMP_TARGET_OFFLOAD="${OMP_TARGET_OFFLOAD:-$(_lux_site_env OMP_TARGET_OFFLOAD MANDATORY)}"   # fail loudly instead of silently running on CPU
  export OMPI_MCA_coll_ucc_enable="${OMPI_MCA_coll_ucc_enable:-$(_lux_site_env OMPI_MCA_coll_ucc_enable 0)}"
  # 2026-12-04: the first real 128-atom job (8 ranks, 1 node, Robin's module) died before SCF iteration 1 with
  # `UCX ERROR ibv_reg_mr ... (rocm) ... Input/output error` (GPU-direct RDMA registration of device memory).
  # Robin's module help lists UCX_IB_GPU_DIRECT_RDMA=no as required for multi-node; it is also needed here.
  # The ucx/1.22.0 module itself exports UCX_IB_GPU_DIRECT_RDMA=y, so a ${VAR:-no} default would never apply: set it
  # unconditionally, override with QE_UCX_GPU_DIRECT_RDMA.
  export UCX_IB_GPU_DIRECT_RDMA="${QE_UCX_GPU_DIRECT_RDMA:-$(_lux_site_env UCX_IB_GPU_DIRECT_RDMA no)}"
  export LIBOMPTARGET_AMDGPU_MAX_ASYNC_COPY_BYTES="${LIBOMPTARGET_AMDGPU_MAX_ASYNC_COPY_BYTES:-$(_lux_site_env LIBOMPTARGET_AMDGPU_MAX_ASYNC_COPY_BYTES 0)}"   # per Robin's module
  export HSA_XNACK="${HSA_XNACK:-$(_lux_site_env HSA_XNACK 0)}"
  local here
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  # --mem=0 on the STEP (2026-12-04): Lux has ConstrainRAMSpace=yes and a 24062M-per-CPU default, so an 8-rank step with
  # -c 1 got only 8 x 24 GB = 192 GB and the 128-atom k4 ranks (23-28 GB RSS each) were OOM-killed. Even `sbatch --exclusive`
  # did not lift the step limit; `#SBATCH --mem=0` was rejected at submission. Ranks may use the node's memory.
  local flags=("${_LUX_SITE_SRUN_FLAGS[@]}")
  (( ${#flags[@]} > 0 )) || flags=(--mpi=pmix)
  local run=(srun -N "${nodes}" --ntasks-per-node="${rpn}" -c "${OMP_NUM_THREADS}" --mem="${_LUX_SITE_SRUN_MEM:-0}"
    --cpu-bind="${cpu_bind}" "${flags[@]}"
    "${here}/lux-gpu-bind.sh" "${PW_BIN}" -npool "${npool}" -i "${input}" "$@")
  if [[ "${output}" == "-" ]]; then
    "${run[@]}"   # output "-": pw.x stdout/stderr stay on this process's stdout/stderr (the checkpoint driver, qe_segments.py, redirects them)
  else
    "${run[@]}" > "${output}" 2> "${output%.out}.err"
  fi
}
