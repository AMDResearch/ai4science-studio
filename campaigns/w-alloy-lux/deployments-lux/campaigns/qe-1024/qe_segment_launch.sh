#!/bin/bash
# One pw.x segment launch for qe_segments.py (QE checkpoint/restart), on the Lux launch stack of this repo:
# lux_srun_pw (srun -> lux-gpu-bind.sh -> pw.x -npool), OMP threads and --cpu-bind from lux-qe-env.sh.
# usage (inside the allocation, from the calculation dir): qe_segment_launch.sh <nnodes> <npool> [pw.in]
# pw.x stdout/stderr go to this process's stdout/stderr; the driver sends them to pw.out / pw.err.
# Needs PROJECT_ROOT and LUX_DIR (as qe_1024_job.sbatch).
set -uo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LUX_DIR="${LUX_DIR:-$(CDPATH= cd -P -- "${SCRIPT_DIR}/../.." && pwd -P)}"
NODES="${1:?nnodes}"; NPOOL="${2:?npool}"; INPUT="${3:-pw.in}"
# shellcheck disable=SC1091
source "${LUX_DIR}/setup/lux-qe-env.sh"
lux_load_qe_modules || exit 2
lux_resolve_pw_bin || exit 2
lux_srun_pw "${NODES}" "${NPOOL}" "${INPUT}" -
