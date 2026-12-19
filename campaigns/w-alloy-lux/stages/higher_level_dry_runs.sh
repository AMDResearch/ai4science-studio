#!/usr/bin/env bash
# Stage higher_level_dry_runs (guide step 8, dry only): engine resource-plan validation, including the plan Studio
# renders from campaign.yaml (set RENDERED_PLAN=<file> to check it). No dispatch, no active-learning run.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
matsim_agents resources plan examples/active_learning/al_config.example.yaml --nodes 2
matsim_agents resources validate examples/active_learning/al_config.example.yaml --nodes 2
if [ -n "${RENDERED_PLAN:-}" ]; then
  matsim_agents resources validate "${RENDERED_PLAN}" --nodes "${ALLOC_NODES:-1}"
fi
# Verified at the pin (OFFLINE-CHECKS 2026-12-03): magnetic policies/generate/collect and properties plan. Dry, no DFT.
matsim_agents magnetic policies
INPUTS_TGZ="${OUTPUT_DIR}/campaign-inputs.tgz"
if [ -f "${INPUTS_TGZ}" ]; then
  WORK="$(mktemp -d "${TMPDIR:-/tmp}/walloy-hl.XXXXXX")"
  trap 'rm -rf "${WORK}"' EXIT
  tar -xzf "${INPUTS_TGZ}" -C "${WORK}"
  IN="${WORK}/out"
  # `magnetic collect` re-reads the UPFs named in pw.in. On Lustre each file open took ~10 s (collect did not finish in
  # 5 min); point the extracted copies at a node-local pseudo copy (MATSIM_PSEUDO_LOCAL, else copied once from
  # MATSIM_PSEUDO_DIR). Rewrites only the path string; the tarball itself is not modified.
  if [ -n "${MATSIM_PSEUDO_DIR:-}" ]; then
    LOCAL_PSEUDO="${MATSIM_PSEUDO_LOCAL:-${WORK}/pseudo}"
    [ -d "${LOCAL_PSEUDO}" ] || cp -r "${MATSIM_PSEUDO_DIR}" "${LOCAL_PSEUDO}"
    grep -rlF "${MATSIM_PSEUDO_DIR}" "${IN}" | xargs -r sed -i "s|${MATSIM_PSEUDO_DIR}|${LOCAL_PSEUDO}|g"
  fi
  matsim_agents magnetic generate "${IN}/pristine_nonmagnetic/structure.extxyz" -o "${OUTPUT_DIR}/magnetic" --structure-id pristine
  # Branches without magnetic species (e.g. W-Ta) have no survey entries to collect.
  if grep -q '"structure_key": *"' "${IN}/campaign_manifest.json"; then
    matsim_agents magnetic collect "${IN}"      # expected: all groups provisional, selected=None (no DFT outputs)
  else
    echo "note: no magnetic survey entries for this composition; skipping magnetic collect"
  fi
else
  echo "note: ${INPUTS_TGZ} absent (run generate_inputs first); skipping magnetic generate/collect"
fi
MATSIM_HYDRAGNN_LOGDIR="${MATSIM_HYDRAGNN_LOGDIR:-/tmp}" matsim_agents properties plan examples/materials_properties/w_bcc_hydragnn.yaml
# Not wired (arguments not verified from Studio): neb prepare/validate on the 16-atom example, active-learning init-campaign.
echo "higher_level_dry_runs done (no dispatch)"
