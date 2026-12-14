#!/usr/bin/env bash
# Campaign monitor: event log, HTTP API and dashboard. Writes under --root and, with --run-dir, that run dir's agents.jsonl; never submits.
#   tools/hpc/campaign_monitor.sh [--root DIR] [--host ADDR] [--port N] [--run-dir DIR --campaign NAME [--campaign-yaml FILE] [--no-slurm]]
# Needs python with PyYAML (AI4S_PYTHON, else python3). See docs/campaign-monitor.md.
set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHONPATH="${here}/..${PYTHONPATH:+:${PYTHONPATH}}" exec "${AI4S_PYTHON:-python3}" -m campaign_monitor "$@"
