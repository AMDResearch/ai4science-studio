#!/usr/bin/env bash
# Stage generate_inputs (guide step 3): 18 prepared entries (15 SCF + 3 NEB). Login node, nothing submitted.
# Generates under node-local /tmp and writes a tarball (Lustre small-file latency); pw.in embeds MATSIM_PSEUDO_DIR.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
: "${MATSIM_PSEUDO_DIR:?set MATSIM_PSEUDO_DIR (see stage stage_pseudopotentials)}"
export MATSIM_PSEUDO_DIR
mkdir -p "${OUTPUT_DIR}"
"${LUX_DIR}/launchers/prepare-walloy-lux.sh" full "${OUTPUT_DIR}/campaign-inputs"
