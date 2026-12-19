#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == -m && "${2:-}" == matsim_agents.backends.mlip.training.finetune_hydragnn_newhead ]]; then
  shift 2
  exec "${WALLOY_REAL_PY:?}" "$(dirname "${BASH_SOURCE[0]}")/finetune_recipe.py" "$@"
fi
exec "${WALLOY_REAL_PY:?}" "$@"