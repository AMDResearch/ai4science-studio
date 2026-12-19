#!/usr/bin/env bash
# Read-only agent overview (terminal table; JSON/JSONL; filters). Runs only squeue/sacct; never submits or writes to a run dir.
#   tools/hpc/agent_overview.sh campaigns/w-alloy-lux/campaign.yaml [--type monitor,science] [--where lux_compute] [--state running]
#                               [--run-dir DIR] [--no-slurm] [--json|--jsonl] [--wide] [--node-hour-cap N]
# Needs python with PyYAML + jsonschema (AI4S_PYTHON, else python3). See docs/agent-overview.md.
set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHONPATH="${here}/..${PYTHONPATH:+:${PYTHONPATH}}" exec "${AI4S_PYTHON:-python3}" -m ai4s_agents "$@"
