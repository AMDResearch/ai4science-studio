#!/usr/bin/env bash
# Sourced by stage scripts. Inputs come from the environment that tools/hpc/campaign_launch.sh prepares.
# Required: MATSIM_AGENTS_REPO (engine checkout at the campaign pin) and ONE python source:
#   MATSIM_PY               a python with matsim_agents deps (e.g. a venv built from the engine at the pin), or
#   MATSIM_CONTAINER=1      run python inside the ROCm PyTorch SIF (has torch): needs MATSIM_SIF; optional
#                           MATSIM_CONTAINER_OVERLAY (ext3 .img, mounted :ro), MATSIM_CONTAINER_PYPATH (dir inside the
#                           image/overlay with the pip-installed matsim_agents deps, default /opt/matsim-pkgs) and
#                           MATSIM_CONTAINER_ROCM=1 (adds --rocm; GPU nodes only), MATSIM_CONTAINER_ENV (comma-separated KEY=VAL
#                           passed with --env, e.g. MPI4PY_LIBMPI=... for the HydraGNN overlay). Build recipe: recipes/w-alloy-lux/torch-container.md.
# Optional: OUTPUT_DIR (default ./walloy-run-<date>), MATSIM_PSEUDO_DIR.
: "${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO}"
if [[ "${MATSIM_CONTAINER:-0}" == "1" ]]; then
  : "${MATSIM_SIF:?MATSIM_CONTAINER=1 needs MATSIM_SIF (ROCm PyTorch SIF)}"
  _wrap="$(mktemp "${TMPDIR:-/tmp}/matsim-py.XXXXXX")"
  {
    echo '#!/usr/bin/env bash'
    echo 'exec apptainer exec ${MATSIM_CONTAINER_ROCM:+--rocm} \'
    echo '  ${MATSIM_CONTAINER_OVERLAY:+--overlay "${MATSIM_CONTAINER_OVERLAY}:ro"} \'
    echo '  --bind "${MATSIM_AGENTS_REPO}:${MATSIM_AGENTS_REPO}" --bind "${OUTPUT_DIR}:${OUTPUT_DIR}" \'
    echo '  ${MATSIM_PSEUDO_DIR:+--bind "${MATSIM_PSEUDO_DIR}:${MATSIM_PSEUDO_DIR}"} \'
    echo '  ${MATSIM_CONTAINER_ENV:+--env "${MATSIM_CONTAINER_ENV}"} \'
    echo '  --env "PYTHONPATH=${MATSIM_AGENTS_REPO}/src:${MATSIM_CONTAINER_PYPATH:-/opt/matsim-pkgs}" \'
    echo '  "${MATSIM_SIF}" python3 "$@"'
  } > "${_wrap}"
  chmod +x "${_wrap}"
  export MATSIM_PY="${_wrap}"
  export MATSIM_AGENTS_REPO MATSIM_SIF MATSIM_CONTAINER_OVERLAY MATSIM_CONTAINER_PYPATH MATSIM_CONTAINER_ROCM MATSIM_CONTAINER_ENV MATSIM_PSEUDO_DIR
fi
: "${MATSIM_PY:?set MATSIM_PY (python with matsim_agents deps, e.g. an environment built from the engine at the pin) or MATSIM_CONTAINER=1}"
export PROJECT_ROOT="${MATSIM_AGENTS_REPO}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export XALT_EXECUTABLE_TRACKING=no
# Bound BLAS/OpenMP threads: the default (all cores) oversubscribes a busy login node.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-$PWD/walloy-run-$(date +%Y%m%d)}"
STAGE_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LUX_DIR="$(CDPATH= cd -P -- "${STAGE_DIR}/../deployments-lux" && pwd -P)"
export LUX_DIR OUTPUT_DIR
cd "${PROJECT_ROOT}" || exit 2
# The engine installs a `matsim-agents` entry point (matsim_agents.cli:app) but has no __main__; call the app directly.
matsim_agents() { "${MATSIM_PY}" -c 'from matsim_agents.cli import app; app()' "$@"; }
