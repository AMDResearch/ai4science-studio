#!/usr/bin/env bash
# Stage defect_catalog: enumerate defect states (vacancy, SIA dumbbells, clusters, solute complexes) for the six-element cell.
# GUARDED: needs the engine `matsim-agents defects catalog` subcommand, which does not exist at the campaign pin (4f8821c5). It is added by the
# matsim-agents kinetics/defect-catalog PR; this stage exits 6 until the pin is bumped to a commit that contains it. Plan/validate only.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
mkdir -p "${OUTPUT_DIR}/logs"
if ! matsim_agents defects catalog --help >/dev/null 2>&1; then
  echo "BLOCKED: 'matsim-agents defects catalog' is not in the engine at the pin; merge the engine PR and bump engine.commit (config/defect-catalog-lux.yaml is a schema-pending draft)"; exit 6
fi
echo "engine subcommand present; align config/defect-catalog-lux.yaml to its schema, then run it with approval (not automated here)"
matsim_agents defects catalog --help | tee "${OUTPUT_DIR}/logs/defect_catalog-help.log"
