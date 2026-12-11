#!/usr/bin/env bash
# Stage active_learning (guide step 8): prepare the production config; AL_RUN=1 executes the engine loop after approval.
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
# NEB active learning: one AL config per transition from defect_neb_mlip, so barriers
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
if [[ "${AL_RUN:-0}" != 1 ]]; then
  echo "active_learning prepared: ${AL_DIR}; execution requires coordinator approval (AL_RUN=1)"
  exit 0
fi
# An own approval reserves what is left of it, so at least one cycle (1,300 node-hours), not exactly that.
if [[ "${BUDGET_RESERVED:-0}" != 1 ]] || ! awk -v h="${BUDGET_NODE_HOURS:-0}" 'BEGIN { exit !(h + 0 >= 1300) }'; then
  echo "BLOCKED (exit 5): active-learning cycle requires its 1,300 node-hour reservation from the campaign coordinator" >&2
  exit 5
fi

missing=()
for ((m = 0; m < 10; m++)); do
  v="AL_MODEL_${m}"
  [[ -n "${!v:-}" && -f "${!v}/ft_model.pk" ]] || missing+=("${v} (completed ensemble checkpoint)")
done
SELECTION="${OUTPUT_DIR}/agents/al-agent/cycle-selection.json"
mkdir -p "$(dirname "${SELECTION}")"
if [[ ! -s "${SELECTION}" ]]; then
  PYTHONPATH="${STAGE_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" "${MATSIM_PY}" -m campaign_agents al-select \
    "${STAGE_DIR}/../campaign.yaml" --output-dir "${OUTPUT_DIR}" --llm > "${SELECTION}.tmp"
  mv "${SELECTION}.tmp" "${SELECTION}"
fi
SEED_DIR="${OUTPUT_DIR}/al-seeds"
AL_SEED_FILES="$("${MATSIM_PY}" "${STAGE_DIR}/prepare_al_seeds.py" "${STAGE_DIR}/.." "${SEED_DIR}" "${SELECTION}")"
for v in AL_BENCH_DIR AL_REFERENCE_MANIFEST PW_BIN PW_WRAPPER PSEUDO_DIR HYDRAGNN_DIR; do
  [[ -n "${!v:-}" ]] || {
    case "$v" in
      AL_SEED_FILES) ;;
      AL_BENCH_DIR) ;;
      AL_REFERENCE_MANIFEST) ;;
      PW_BIN) ;;
      PW_WRAPPER) ;;
      PSEUDO_DIR) ;;
      HYDRAGNN_DIR) ;;
    esac
  }
done
if (( ${#missing[@]} )); then
  echo "BLOCKED (exit 3): approved AL inputs are not wired yet: ${missing[*]}" >&2
  echo "Set the owner-selected tier/temperature seeds and runtime paths in the campaign/site handoff; no AL job was started." >&2
  exit 3
fi
AL_CHECKPOINT="${AL_CHECKPOINT:-ft_model.pk}"
AL_OUT="${AL_OUT:-${OUTPUT_DIR}/active-learning/campaign}"
export AL_CHECKPOINT AL_OUT
RUN_CFG="${AL_DIR}/al-run.yaml"
cp "${AL_DIR}/al-production.yaml" "${RUN_CFG}"
AL_N_SELECT="${AL_N_SELECT:-100}"
AL_MAX_DFT="${AL_MAX_DFT:-200}"
"${MATSIM_PY}" - "${RUN_CFG}" "${AL_N_SELECT}" "${AL_MAX_DFT}" "${AL_OUT}" "${SELECTION}" "${AL_SEED_FILES}" <<'PY'
import json, os, pathlib, sys, yaml
p=pathlib.Path(sys.argv[1]); data=yaml.safe_load(p.read_text())
data["acquisition"]["n_select"]=int(sys.argv[2])
data["loop"]["max_dft_calculations"]=int(sys.argv[3])
root=pathlib.Path(sys.argv[4])
selection=json.loads(pathlib.Path(sys.argv[5]).read_text())
data["vars"]["AL_T_K"]=str(selection["temperature_K"])
data["vars"]["AL_KPTS"]={54:"[6, 6, 6]",128:"[5, 5, 5]",250:"[4, 4, 4]",432:"[3, 3, 3]",1024:"[3, 3, 3]"}[int(selection["tier_sites"])]
data["vars"]["AL_SEED_FILES"]=sys.argv[6]
completed=[]
for state_path in root.glob("iteration_*/state.json"):
  try: state=json.loads(state_path.read_text())
  except (OSError, ValueError): continue
  if state.get("status")=="complete": completed.append(int(state.get("iteration",0)))
data["loop"]["n_iterations"]=(max(completed)+2) if completed else 1
p.write_text(yaml.safe_dump(data, sort_keys=False))
PY
matsim_agents active-learning validate-config "${RUN_CFG}" 2>&1 | tee "${OUTPUT_DIR}/logs/al-run-validate.log"
matsim_agents active-learning run "${RUN_CFG}" 2>&1 | tee "${OUTPUT_DIR}/logs/al-run.log"
LABELS="${AL_OUT}/dataset.extxyz"
[[ -s "${LABELS}" ]] || { echo "BLOCKED: AL loop did not produce ${LABELS}" >&2; exit 3; }
CYCLE_LABELS="${AL_OUT}/cycle-labels.extxyz"
DFT_LABEL_COUNT="$(${MATSIM_PY} - "${AL_OUT}" "${LABELS}" "${CYCLE_LABELS}" <<'PY'
import json, pathlib, sys
from ase.io import read, write
root, dataset, out = map(pathlib.Path, sys.argv[1:])
states=sorted(root.glob("iteration_*/state.json"))
if not states: raise SystemExit("no completed AL iteration state.json found")
state=json.loads(states[-1].read_text())
if state.get("status") != "complete": raise SystemExit(f"latest AL iteration is not complete: {state.get('status')}")
ids=set(state.get("selected_candidate_ids", []))
frames=read(dataset, index=":")
cycle=[a for a in frames if str(a.info.get("candidate_id", "")) in ids]
if not cycle: raise SystemExit("latest AL iteration has no selected labelled frames in dataset.extxyz")
write(out, cycle, format="extxyz")
print(int(state.get("n_dft_converged", 0)))
PY
)"
(( DFT_LABEL_COUNT > 0 )) || { echo "BLOCKED: latest AL iteration appended no DFT labels" >&2; exit 3; }
MODELS=(); for ((m = 0; m < 10; m++)); do v="AL_MODEL_${m}"; MODELS+=("${!v}"); done
PYTHONPATH="${STAGE_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" "${MATSIM_PY}" -m campaign_agents uq \
  "${STAGE_DIR}/../campaign.yaml" check --output-dir "${OUTPUT_DIR}" --models "${MODELS[@]}" \
  --labels "${CYCLE_LABELS}" --dft-used "${DFT_LABEL_COUNT}" \
  2>&1 | tee "${OUTPUT_DIR}/logs/al-uq-check.log"
echo "active_learning cycle complete: ${AL_OUT}; next-cycle.env controls continuation"
