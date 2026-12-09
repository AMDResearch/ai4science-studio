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
if step_done "${AL_DIR}"; then
  echo "active_learning: ${AL_DIR} already prepared (.complete); reused"
else
step_restart "${AL_DIR}"
matsim_agents active-learning init-campaign "${AL_DIR}" --mlip-config examples/mlip/hydragnn-gfm.yaml --dft-backend qe \
  --composition W --element Ta --element Cr --element V --element Hf --element Mo \
  2>&1 | tee "${OUTPUT_DIR}/logs/al-init.log"
AL_YAML="$(find "${AL_DIR}" -maxdepth 1 -name '*.yaml' | sort | head -1)"
# A fresh al.yaml has unapproved placeholders by design, so a validation failure is reported, not fatal.
matsim_agents active-learning validate-config "${AL_YAML}" 2>&1 | tee "${OUTPUT_DIR}/logs/al-validate.log" || echo "NOTE: al.yaml needs review/approvals before it validates (expected for a fresh campaign)"
# Production AL config: the engine template (PR #165) with the campaign's 10-member ensemble and mixing_beta 0.1 +
# mixing_ndim 12 (owner, 2026-12-08). Copied as a TEMPLATE (needs AL_* variables, see its header); not validated here.
cp "${STAGE_DIR}/../config/al.yaml" "${AL_DIR}/al-production.yaml"
grep -q 'mixing_beta: 0.1, mixing_ndim: 12' "${AL_DIR}/al-production.yaml" \
  || { echo "FAIL: ${AL_DIR}/al-production.yaml lacks mixing_beta 0.1 and mixing_ndim 12" >&2; exit 1; }
echo "copied the campaign production AL config to ${AL_DIR}/al-production.yaml (10 members, beta 0.1, ndim 12)"
# NEB active learning: one AL config per stage-25 transition (MLIP endpoints relaxed by defect_neb_mlip), so the barriers
# that kmc and cluster_dynamics use are sampled where the ensemble disagrees. Skipped until defect_neb_mlip has run.
NEB_SUMMARY="${OUTPUT_DIR}/neb-mlip/summary.json"
if [[ -f "${NEB_SUMMARY}" ]]; then
  "${MATSIM_PY}" -I "${STAGE_DIR}/render_neb_al_configs.py" "${AL_DIR}/al-production.yaml" "${NEB_SUMMARY}" \
    "${AL_DIR}/neb" 2>&1 | tee "${OUTPUT_DIR}/logs/al-neb-render.log"
else
  echo "NEB active learning: ${NEB_SUMMARY} not found (defect_neb_mlip has not run); MD sampling only"
fi
step_complete "${AL_DIR}"
fi
# Uncertainty check (owner 2026-12-08): AL_MIN_UNC is fixed at 0.02 eV/A. A retrained ensemble (model hashes) must pass
# the check of that fixed threshold on held-out labels, and every cycle's check on new labels, or the cycle is refused.
ENS_ENV="${OUTPUT_DIR}/finetune-ensemble/ensemble.env"
if [[ -f "${ENS_ENV}" ]]; then
  # shellcheck disable=SC1090
  source "${ENS_ENV}"
  NEXT="${OUTPUT_DIR}/agents/al-agent/next-cycle.env"
  if [[ -f "${NEXT}" ]]; then
    source "${NEXT}"
  fi
  models=(); for ((m = 0; ; m++)); do v="AL_MODEL_${m}"; [[ -n "${!v:-}" ]] || break; models+=("${!v}"); done
  if [[ -f "${models[0]}/${AL_CHECKPOINT:-ft_model.pk}" ]]; then
    rc=0
    PYTHONPATH="${STAGE_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" "${MATSIM_PY}" -m campaign_agents uq \
      "${STAGE_DIR}/../campaign.yaml" gate --output-dir "${OUTPUT_DIR}" --models "${models[@]}" || rc=$?
    # 0: run (the AL agent's budget is in next-cycle.env); 3: not checked yet (retry); 6: the AL agent stopped AL.
    if [[ "${rc}" == 6 ]]; then
      echo "active_learning: AL stopped by the AL agent; the workflow continues with the best qualified MLIP"; exit 0
    fi
    [[ "${rc}" == 0 ]] || { echo "BLOCKED: uncertainty check of the fixed AL_MIN_UNC 0.02 (see the message above)" >&2; exit "${rc}"; }
    NEXT="${OUTPUT_DIR}/agents/al-agent/next-cycle.env"
    [[ -f "${NEXT}" ]] && echo "AL budget for this cycle (AL agent): source ${NEXT} before the AL run ($(grep -h '^export AL_' "${NEXT}" | tr '\n' ' '))"
  fi
else
  echo "BLOCKED: ${ENS_ENV} missing; finetune_ensemble must produce the model handoff before AL can run" >&2
  exit 3
fi
echo "active_learning (prepare only) done: ${AL_DIR}; the AL loop was not started"
