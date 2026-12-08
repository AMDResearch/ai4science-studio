#!/usr/bin/env bash
# Stage active_learning (guide step 8), PREPARE ONLY: generate and validate the AL campaign config. Login node, CPU.
# The engine's AL loop needs DFT labels (resources.dft.enabled) and runs live; this stage never starts it. With DFT off, the
# frozen-HydraGNN MLIP is exercised by the MLIP/MD smoke stages, not here. Run `active-learning run` manually after approval.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
# Default checkout is <dir of the engine>/HydraGNN-e4b-frozen-<pin>; set HYDRAGNN_ROOT (or PROJ) if it lives elsewhere.
source "${PROJECT_ROOT}/deployments/common/hydragnn-env.sh" \
  || { echo "FAIL: no pinned HydraGNN checkout; set HYDRAGNN_ROOT to a clean checkout at the commit in the engine's benchmarks/e4_mlip/frozen-source.json" >&2; exit 7; }
AL_DIR="${OUTPUT_DIR}/al-campaign"
mkdir -p "${OUTPUT_DIR}/logs"
[[ -e "${AL_DIR}" ]] && { echo "refusing to overwrite ${AL_DIR}" >&2; exit 2; }
matsim_agents active-learning init-campaign "${AL_DIR}" --mlip-config examples/mlip/hydragnn-gfm.yaml --dft-backend qe \
  --composition W --element Ta --element Cr --element V --element Hf --element Mo \
  2>&1 | tee "${OUTPUT_DIR}/logs/al-init.log"
AL_YAML="$(find "${AL_DIR}" -maxdepth 1 -name '*.yaml' | sort | head -1)"
# A fresh al.yaml has unapproved placeholders by design, so a validation failure is reported, not fatal.
matsim_agents active-learning validate-config "${AL_YAML}" 2>&1 | tee "${OUTPUT_DIR}/logs/al-validate.log" || echo "NOTE: al.yaml needs review/approvals before it validates (expected for a fresh campaign)"
# Production strategy of the engine (PR #165, in engine.commit): size-tiered labels, four-seed ensemble. Copied as a TEMPLATE
# (needs AL_* variables, see its header); it is not validated here and is not config/al.yaml (the 2026-12-06 owner decisions).
PROD_AL="${MATSIM_AGENTS_REPO}/campaigns/wtacrvhfmo/al.yaml"
if [[ -f "${PROD_AL}" ]]; then
  cp "${PROD_AL}" "${AL_DIR}/al-production.yaml"
  # Owner decision 2026-12-08: mixing_beta 0.1 across the campaign (the engine template has 0.3).
  sed -i -E 's/(mixing_beta: *)[0-9.]+/\10.1/' "${AL_DIR}/al-production.yaml"
  grep -q 'mixing_beta: 0.1' "${AL_DIR}/al-production.yaml" \
    || { echo "FAIL: could not set mixing_beta 0.1 in ${AL_DIR}/al-production.yaml" >&2; exit 1; }
  echo "copied the engine production AL template to ${AL_DIR}/al-production.yaml (mixing_beta set to 0.1)"
else
  echo "NOTE: ${PROD_AL} not found; the engine checkout predates PR #165" >&2
fi
echo "active_learning (prepare only) done: ${AL_DIR}; the AL loop was not started"
