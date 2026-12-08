#!/usr/bin/env bash
# Stage generate_inputs (guide step 3): 18 prepared entries (15 SCF + 3 NEB). Login node, nothing submitted.
# Generates under node-local /tmp and writes a tarball (Lustre small-file latency); pw.in embeds MATSIM_PSEUDO_DIR.
# Generation = `matsim-agents dft prepare campaign` on the engine file plus the site overlay (prepare-walloy-lux.sh; AI4S_PREPARE_LEGACY=1 = old path).
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
: "${MATSIM_PSEUDO_DIR:?set MATSIM_PSEUDO_DIR (see stage stage_pseudopotentials)}"
export MATSIM_PSEUDO_DIR
# SCF profile: campaign.yaml engine.scf_profile unless the launcher already exported AI4S_SCF_PROFILE. Without it,
# prepare-walloy-lux.sh would fall back to the legacy lux-large-metal overrides (electron_maxstep 150, not the 200 of
# hard-metal-conservative).
if [[ -z "${AI4S_SCF_PROFILE:-}" ]]; then
  AI4S_SCF_PROFILE="$(sed -n 's/^  scf_profile: *\([A-Za-z0-9_.-]\+\).*/\1/p' "${STAGE_DIR}/../campaign.yaml" | head -1)"
fi
[[ -n "${AI4S_SCF_PROFILE}" ]] || { echo "FAIL: no SCF profile (set AI4S_SCF_PROFILE or engine.scf_profile in campaign.yaml)" >&2; exit 7; }
export AI4S_SCF_PROFILE
mkdir -p "${OUTPUT_DIR}"
"${LUX_DIR}/launchers/prepare-walloy-lux.sh" full "${OUTPUT_DIR}/campaign-inputs"
