#!/usr/bin/env bash
# Stage higher_level_dry_runs (guide step 8, dry only): engine resource-plan validation, including the plan Studio
# renders from campaign.yaml (set RENDERED_PLAN=<file> to check it). No dispatch, no active-learning run.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
matsim_agents resources plan examples/active_learning/al_config.example.yaml --nodes 2
matsim_agents resources validate examples/active_learning/al_config.example.yaml --nodes 2
if [ -n "${RENDERED_PLAN:-}" ]; then
  matsim_agents resources validate "${RENDERED_PLAN}"
fi
echo "higher_level_dry_runs done (no dispatch)"
