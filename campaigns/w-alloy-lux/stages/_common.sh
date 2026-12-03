#!/usr/bin/env bash
# Sourced by stage scripts. Inputs come from the environment that tools/hpc/campaign_launch.sh prepares.
# Required: MATSIM_AGENTS_REPO (engine checkout at the campaign pin), MATSIM_PY (python with matsim_agents deps).
# Optional: OUTPUT_DIR (default ./walloy-run-<date>), MATSIM_PSEUDO_DIR.
: "${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO}"
: "${MATSIM_PY:?set MATSIM_PY (python with matsim_agents deps, e.g. an environment built from the engine at the pin)}"
export PROJECT_ROOT="${MATSIM_AGENTS_REPO}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export XALT_EXECUTABLE_TRACKING=no
OUTPUT_DIR="${OUTPUT_DIR:-$PWD/walloy-run-$(date +%Y%m%d)}"
STAGE_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LUX_DIR="$(CDPATH= cd -P -- "${STAGE_DIR}/../deployments-lux" && pwd -P)"
export LUX_DIR OUTPUT_DIR
cd "${PROJECT_ROOT}" || exit 2
# The engine installs a `matsim-agents` entry point (matsim_agents.cli:app) but has no __main__; call the app directly.
matsim_agents() { "${MATSIM_PY}" -c 'from matsim_agents.cli import app; app()' "$@"; }
