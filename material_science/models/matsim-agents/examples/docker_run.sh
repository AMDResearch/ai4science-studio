#!/usr/bin/env bash
# docker_run.sh — matsim-agents' nb2o5-discovery recipe does not run in a
# container on this cluster.
#
# Reason: MACE/FIRE relaxation here is CPU-only, and the LLM hypothesis loop
# talks to an existing Ignite-hosted vLLM proxy over HTTP — there is nothing
# GPU- or container-specific to provision, and this lab's policy forbids
# self-hosted LLM/SLURM/container jobs for this tool. Set up a plain venv
# instead:
#
#   python3 -m venv "${MATSIM_VENV:-./venv-matsim}"
#   "${MATSIM_VENV:-./venv-matsim}/bin/pip" install -e "$MATSIM_AGENTS_REPO"
#
# Then run: ./run_nb2o5_discovery.sh (see README for required env vars).

set -euo pipefail

echo "matsim-agents' nb2o5-discovery recipe runs as a bare Python venv, not a container."
echo "See the comment block at the top of this script for the one-time venv setup,"
echo "and recipes/nb2o5-discovery/README.md for the full environment-variable contract."
exit 0
