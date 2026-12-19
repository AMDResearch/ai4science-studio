#!/usr/bin/env bash
# S4: golden snapshot of what the Lux QE wrappers SUBMIT and how the job scripts LAUNCH pw.x, without Slurm or a GPU.
#  (a) wrapper dry runs (no SUBMIT=1): the printed `sbatch` line for the known shapes
#      k4: 1 node, k6: 3 nodes, k8: 4 nodes, 1,024 atoms: 8 nodes; default and explicit walltime; QOS; bad account.
#  (b) job-script bodies (qe_kconv_job.sbatch, qe_1024_job.sbatch) run with a fake `srun`, `module`, `date` and pw.x on an
#      env -i PATH: records the module loads, the srun argv and the exported launch env for NODES/NPOOL and OMP 1 and 16.
# Proves command construction only (not performance, not that pw.x runs). `--update` rewrites tests/golden/wrappers.
set -euo pipefail
# shellcheck source=tools/regress/_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
regress_parse_args wrappers "$@"

LUX="${REGRESS_ROOT}/campaigns/w-alloy-lux/deployments-lux"
FAKE_ENGINE="${SCRATCH}/engine"; FAKE_BIN="${SCRATCH}/bin"; FAKE_HOME="${SCRATCH}/home"
mkdir -p "${FAKE_ENGINE}" "${FAKE_BIN}" "${FAKE_HOME}" "${SCRATCH}/out"

cat > "${FAKE_BIN}/srun" <<'F'
#!/bin/bash
echo "SRUN ARGV: $*"
echo "SRUN ENV:"
env | grep -E '^(OMP_|OMPI_|UCX_|HSA_|LIBOMPTARGET|PW_BIN=|SRUN_|RANKS_PER)' | sort | sed 's/^/  /'
unset_vars=""; for v in OMP_PLACES OMP_PROC_BIND; do [ -n "${!v+x}" ] || unset_vars="$unset_vars $v"; done
echo "  (unset:${unset_vars})"
# make the job script see a successful pw.x output
printf ' convergence has been achieved in  41 iterations\n!    total energy              =   -1.0 Ry\n     JOB DONE.\n'
exit 134
F
cat > "${FAKE_BIN}/module" <<'F'
#!/bin/bash
echo "MODULE: $*" >&2
F
printf '#!/bin/bash\necho "<DATE>"\n' > "${FAKE_BIN}/date"
printf '#!/bin/bash\nexit 0\n' > "${FAKE_BIN}/pw.x"
chmod +x "${FAKE_BIN}"/*

norm() { REGRESS_ROOT="${REGRESS_ROOT}" FAKE_ENGINE="${FAKE_ENGINE}" FAKE_HOME="${FAKE_HOME}" \
         regress_normalise | sed -e "s#${FAKE_BIN}#<FAKEBIN>#g" -e 's#[0-9a-f]\{64\}#<SHA256>#g'; }
cleanenv=(env -i PATH="${FAKE_BIN}:/usr/bin:/bin" HOME="${FAKE_HOME}" LANG=C LC_ALL=C)

# (a) wrapper dry runs --------------------------------------------------------------------------
mkdir -p "${SCRATCH}/out/sbatch"
wrap() {  # wrap <name> <wrapper> [VAR=val ...]
  local name="$1" w="$2"; shift 2
  { local rc=0
    "${cleanenv[@]}" MATSIM_AGENTS_REPO="${FAKE_ENGINE}" "$@" "${LUX}/launchers/${w}" 2>&1 || rc=$?
    echo "[exit ${rc}]"; } | norm > "${SCRATCH}/out/sbatch/${name}.txt"
}
K="KCONV_DIR=${SCRATCH}/kconv"
wrap kconv-k4-1node          submit-qe-kconv-lux.sh "${K}" MESHES=4 NODES=1
wrap kconv-k6-3nodes         submit-qe-kconv-lux.sh "${K}" MESHES=6 NODES=3
wrap kconv-k8-4nodes         submit-qe-kconv-lux.sh "${K}" MESHES=8 NODES=4 WALLTIME=02:00:00
wrap kconv-defaults          submit-qe-kconv-lux.sh "${K}"
wrap kconv-qos-ven136        submit-qe-kconv-lux.sh "${K}" ACCOUNT=ven136 QOS=debug
wrap kconv-bad-account       submit-qe-kconv-lux.sh "${K}" ACCOUNT=nope
wrap kconv-omp1-passthrough  submit-qe-kconv-lux.sh "${K}" MESHES=4 OMP_NUM_THREADS=1   # OMP_* is NOT forwarded by the wrapper; export=ALL carries it at run time
wrap q1024-8nodes            submit-qe-1024-lux.sh  CALC_DIR="${SCRATCH}/calc" NODES=8
wrap q1024-defaults          submit-qe-1024-lux.sh  CALC_DIR="${SCRATCH}/calc"
wrap q1024-qos-ven136        submit-qe-1024-lux.sh  CALC_DIR="${SCRATCH}/calc" ACCOUNT=ven136 QOS=debug WALLTIME=24:00:00

# (b) job-script bodies with fake srun --------------------------------------------------------
mkdir -p "${SCRATCH}/out/jobs" "${SCRATCH}/kconv" "${SCRATCH}/calc"
for m in 4 6 8; do mkdir -p "${SCRATCH}/kconv/k${m}"; printf '&system\n nat = 128\n/\nK_POINTS automatic\n%s %s %s 0 0 0\n' "${m}" "${m}" "${m}" > "${SCRATCH}/kconv/k${m}/pw.in"; done
printf '&system\n nat = 1024\n/\nK_POINTS automatic\n3 3 3 0 0 0\n' > "${SCRATCH}/calc/pw.in"
job() {  # job <name> <sbatch script> [VAR=val ...]
  local name="$1" sb="$2"; shift 2
  rm -f "${SCRATCH}"/kconv/k*/pw.out "${SCRATCH}"/calc/pw.out
  { local rc=0
    "${cleanenv[@]}" PROJECT_ROOT="${FAKE_ENGINE}" LUX_DIR="${LUX}" SLURM_JOB_ID=1 "$@" \
      bash "${LUX}/campaigns/qe-1024/${sb}" 2>&1 || rc=$?
    echo "[exit ${rc}]"
    for f in "${SCRATCH}"/kconv/k*/pw.out "${SCRATCH}"/calc/pw.out; do [ ! -f "$f" ] || { echo "--- pw.out (written by fake srun)"; cat "$f"; }; done; } | norm > "${SCRATCH}/out/jobs/${name}.txt"
}
for omp in 1 16; do
  job "kconv-k4-1node-omp${omp}"  qe_kconv_job.sbatch SLURM_JOB_NUM_NODES=1 KCONV_DIR="${SCRATCH}/kconv" MESHES=4 OMP_NUM_THREADS=${omp}
  job "kconv-k6-3nodes-omp${omp}" qe_kconv_job.sbatch SLURM_JOB_NUM_NODES=3 KCONV_DIR="${SCRATCH}/kconv" MESHES=6 OMP_NUM_THREADS=${omp}
  job "q1024-8nodes-omp${omp}"    qe_1024_job.sbatch  SLURM_JOB_NUM_NODES=8 CALC_DIR="${SCRATCH}/calc" OMP_NUM_THREADS=${omp} QE_CHECKPOINT=0
done
job kconv-k4-omp-default   qe_kconv_job.sbatch SLURM_JOB_NUM_NODES=1 KCONV_DIR="${SCRATCH}/kconv" MESHES=4
job q1024-omp-default      qe_1024_job.sbatch  SLURM_JOB_NUM_NODES=8 CALC_DIR="${SCRATCH}/calc"   # QE_CHECKPOINT unset: default 0 (one plain launch)
job q1024-4nodes-no-npool  qe_1024_job.sbatch  SLURM_JOB_NUM_NODES=4 CALC_DIR="${SCRATCH}/calc" QE_CHECKPOINT=0
# QE checkpoint/restart is OPT-IN (QE_CHECKPOINT=1; default 0 since 2026-12-07: segment restarts are untested with this launch stack on Lux). It needs the engine python: refused without it.
job q1024-checkpoint-no-python qe_1024_job.sbatch SLURM_JOB_NUM_NODES=8 CALC_DIR="${SCRATCH}/calc" QE_CHECKPOINT=1
regress_finish "S4 golden_wrappers ($(find "${SCRATCH}/out" -type f | wc -l) shapes)"
