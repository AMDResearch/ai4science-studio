#!/usr/bin/env bash
# Stage finetune: fine-tune HydraGNN branch-7 on the campaign's own QE labels with the engine path of
# docs/hydragnn-finetune-dataset-protocol.md section 4 (engine #101/#102/#143/#144):
#   1. scripts/datasets/finetune_training_set.py build   (CPU; formation-energy training set, elemental
#      references, physics-reference.yaml, eval-crystals.txt with Cr afm=M at the DFT moment)
#   2. deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh   (1 Lux node: node_sum readout, unfrozen,
#      one variant per GPU; a magnetic variant with the moment inputs and its non-magnetic control)
#   3. hand-off: the trained model is qualified by stages/mlip_qualification.sh (the campaign gate,
#      unchanged). The job's own per-variant evaluation is a screen, not the gate.
# Default = plan: checks the inputs and prints the commands. BUILD=1 runs step 1 here (CPU, minutes).
# Step 2 is never submitted by this script: it prints the sbatch line, which needs approval.
#
# Inputs:
#   FT_ROUNDS     (required) space-separated finished round dirs, each holding labelled.extxyz (the
#                 output of near_equilibrium_qe.py collect) and manifest.json. A round still being
#                 labelled has no labelled.extxyz and is refused; this stage never writes into a round.
#                 Only 180/2160 Ry rounds are training data (round 0 is the 54-site cell, k 6x6x6);
#                 older label sets never are.
#   FT_STRESS_WEIGHT (default 1.0) the stress loss weight of both variants: the unit weight of the
#                 engine fine-tuner's normalised loss, which scales energy, force and stress residuals
#                 to O(1) (stress by the RMS training stress) and weights energy and forces at 1.
#   FT_VARIANTS   default "mag:${FT_STRESS_WEIGHT}:2 ctl:${FT_STRESS_WEIGHT}:0". Campaign rule (owner, 2026-12-06):
#                 the campaign model is the moment-size-head variant (magnetic 2), trained with its
#                 non-magnetic control (0); variant 1 is refused. Every training set is built --moment-head,
#                 and later rounds sample with, and fine-tune from (FT_INIT), the variant-2 model.
#   FT_MAGNETIC_ELEMENTS (default Cr),
#   FT_VALIDATION_SETS (optional validation set names for build --validation-sets),
#   FT_INIT (campaign.yaml default: fine-tune 1 'mh', docs/STARTING_MODEL_2026-12-08.md; else MATSIM_HYDRAGNN_LOGDIR),
#                 FT_DRY_RUN (printed as 1 for the first submission). A recorded starting model is sha256-checked.
#   FT_CONTROL_INIT the initializer of the control (magnetic 0). A fine-tune without magnetic flags
#                 inherits its initializer's moment inputs, so the control never starts from the
#                 magnetic model. Default: FT_INIT when it is not magnetic (round 1: branch-7); when
#                 FT_INIT is a fine-tuned .../model-<name> with moment inputs, the sibling model-ctl
#                 (the previous round's control). Anything else stops and asks for FT_CONTROL_INIT.
# Outputs (OUTPUT_DIR/finetune): data/ (training set), models/ (the job's FT_OUT), handoff.env.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
BUILDER=scripts/datasets/finetune_training_set.py
JOB=deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh
for f in "${BUILDER}" "${JOB}" src/matsim_agents/backends/mlip/training/finetune_hydragnn_newhead.py; do
  [[ -f "${f}" ]] || { echo "BLOCKED: engine checkout has no ${f}; the pin must include engine #101/#144" >&2; exit 6; }
done
if [[ "${FT_PREBUILT_DATA:-0}" == 1 && -n "${FT_DATA:-}" ]]; then
  # Cycle 1: a prebuilt moment-head training set (the starting model's), no label round to build from.
  [[ -f "${FT_DATA}/train.extxyz" && -f "${FT_DATA}/summary.json" ]] || { echo "FAIL: FT_DATA=${FT_DATA} has no train.extxyz/summary.json" >&2; exit 3; }
  mkdir -p "${OUTPUT_DIR}/finetune"
  [[ -e "${OUTPUT_DIR}/finetune/data" ]] || ln -s "$(realpath "${FT_DATA}")" "${OUTPUT_DIR}/finetune/data"
  FT_ROUNDS="${FT_DATA}"
fi
if [[ -z "${FT_ROUNDS:-}" ]]; then
  mapfile -t discovered_rounds < <(find "${OUTPUT_DIR}" -type f -name labelled.extxyz -printf '%h\n' | sort -u)
  FT_ROUNDS="${discovered_rounds[*]}"
fi
: "${FT_ROUNDS:?no finished labelled rounds found; set FT_ROUNDS or run/collect DFT/AL labels into OUTPUT_DIR}"
DEST="${FT_DEST:-${OUTPUT_DIR}/finetune}"
DATA="${DEST}/data"; MODELS="${DEST}/models"
mkdir -p "${DEST}" "${OUTPUT_DIR}/logs"
ROUND_ARGS=()
[[ "${FT_PREBUILT_DATA:-0}" == 1 ]] && FT_ROUNDS=""
for r in ${FT_ROUNDS}; do
  r="$(realpath "${r}")"
  for f in labelled.extxyz manifest.json; do
    [[ -f "${r}/${f}" ]] || { echo "FAIL: ${r}/${f} missing: the round is not collected (still labelling, or collect not run)" >&2; exit 3; }
  done
  ROUND_ARGS+=(--round "${r}/labelled.extxyz" "${r}/manifest.json")
done
BUILD_ARGS=("${ROUND_ARGS[@]}")
[[ -n "${FT_VALIDATION_SETS:-}" ]] && { read -r -a vs <<< "${FT_VALIDATION_SETS}"; BUILD_ARGS+=(--validation-sets "${vs[@]}"); }
BUILD_ARGS+=(--moment-head)   # campaign rule: every training set carries the moment-size head targets
if [[ -n "${FT_QE_CONFIGS:-}" ]]; then
  read -r -a qe_configs <<< "${FT_QE_CONFIGS}"
  for qe_config in "${qe_configs[@]}"; do BUILD_ARGS+=(--qe-config "${qe_config}"); done
fi
BUILD_CMD=("${MATSIM_PY}" "${BUILDER}" build "${BUILD_ARGS[@]}" --out "${DATA}")
if [[ "${FT_PREBUILT_DATA:-0}" == 1 ]]; then
  echo "training set: prebuilt ${DATA} -> $(realpath "${DATA}")"
elif [[ "${BUILD:-0}" == 1 ]]; then
  if step_done "${DATA}"; then
    echo "training set ${DATA} already built (.complete); reused. Move it aside to rebuild."
  else
    step_restart "${DATA}"
    "${BUILD_CMD[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/finetune-training-set.log"
    step_complete "${DATA}"
  fi
else
  echo "plan: training set (BUILD=1 runs it):"; printf '  %q' "${BUILD_CMD[@]}"; echo
fi

INIT="${FT_INIT:-${MATSIM_HYDRAGNN_LOGDIR:-}}"
MAG_EL="${FT_MAGNETIC_ELEMENTS:-Cr}"
FT_STRESS_WEIGHT="${FT_STRESS_WEIGHT:-1.0}"
VARIANTS="${FT_VARIANTS:-mag:${FT_STRESS_WEIGHT}:2 ctl:${FT_STRESS_WEIGHT}:0}"
for v in ${VARIANTS}; do
  [[ "${v##*:}" =~ ^[02]$ ]] || { echo "FAIL: variant ${v}: the campaign uses magnetic 2 (moment-size head) and its control 0 only" >&2; exit 5; }
done
if [[ -f "${DATA}/summary.json" ]] && ! "${MATSIM_PY}" -I -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1])).get("moment_head") else 1)' "${DATA}/summary.json"; then
  echo "FAIL: ${DATA} was built without --moment-head; move it aside and rebuild (BUILD=1)" >&2; exit 5
fi
[[ -n "${INIT}" ]] || { echo "FAIL: set FT_INIT or MATSIM_HYDRAGNN_LOGDIR (branch-7 logdir)" >&2; exit 2; }
require_start_model "${INIT}" || exit 8
# magnetic_features a fine-tune from $1 inherits: exit 0 none (the GFM, or "null"), 3 magnetic,
# 1 unreadable or malformed newhead.json (never treated as non-magnetic).
init_is_magnetic() {
  "${MATSIM_PY}" -I -c 'import json,pathlib,sys
p=pathlib.Path(sys.argv[1])/"newhead.json"
if not p.exists(): sys.exit(0)
d=json.loads(p.read_text())
if not isinstance(d,dict) or "magnetic_features" not in d: sys.exit("newhead.json records no magnetic_features: %s"%p)
sys.exit(3 if d["magnetic_features"] is not None else 0)' "$1"
}
CONTROL_INIT=""
if [[ " ${VARIANTS} " == *:0\ * ]]; then
  if [[ -n "${FT_CONTROL_INIT:-}" ]]; then
    CONTROL_INIT="${FT_CONTROL_INIT}"
  else
    rc=0; init_is_magnetic "${INIT}" || rc=$?
    case "${rc}" in
      0) CONTROL_INIT="${INIT}" ;;
      3) [[ "$(basename "${INIT}")" == model-* ]] && CONTROL_INIT="$(dirname "${INIT}")/model-ctl"
         [[ -n "${CONTROL_INIT}" && -d "${CONTROL_INIT}" ]] || {
           echo "FAIL: FT_INIT=${INIT} has moment inputs and has no sibling model-ctl; set FT_CONTROL_INIT to the previous control (or branch-7)" >&2; exit 2; } ;;
      *) echo "FAIL: cannot read the magnetic metadata of FT_INIT=${INIT}" >&2; exit 2 ;;
    esac
  fi
  require_start_model "${CONTROL_INIT}" || exit 8
  rc=0; init_is_magnetic "${CONTROL_INIT}" || rc=$?
  [[ "${rc}" == 0 ]] || { echo "FAIL: control initializer ${CONTROL_INIT} has moment inputs (or unreadable metadata); set FT_CONTROL_INIT to a non-magnetic model or branch-7" >&2; exit 2; }
  if [[ "${CONTROL_INIT}" != "${INIT}" ]] && ! grep -q FT_CONTROL_INIT "${JOB}"; then
    echo "BLOCKED: the pinned engine's ${JOB} has no FT_CONTROL_INIT (ORNL/matsim-agents#155); the control would inherit ${INIT}" >&2; exit 6
  fi
fi
if [[ -f "${DATA}/summary.json" ]]; then
  "${MATSIM_PY}" -I -c 'import json,sys;s=json.load(open(sys.argv[1]));print("training set:", json.dumps({k:s[k] for k in s if k in ("counts","train","validation","moment_head")})[:400])' "${DATA}/summary.json" || true
fi
ai4s_job_wrap finetune
CMD=(sbatch --parsable -A "${ACCOUNT:-}" -p "${PARTITION:-batch}" -N 1 --gpus-per-node="${GPUS_PER_NODE:-8}" -t "${FT_WALLTIME:-00:30:00}"
  -J "${SLURM_JOB_PREFIX:-walloy}-finetune" -o "${DEST}/%x-%j.out" -e "${DEST}/%x-%j.err"
  --export="ALL,PROJECT_ROOT=${MATSIM_AGENTS_REPO},FT_DATA=${DATA},FT_INIT=${INIT},FT_CONTROL_INIT=${CONTROL_INIT},FT_OUT=${MODELS},FT_VARIANTS=${VARIANTS},FT_MAGNETIC_ELEMENTS=${MAG_EL},FT_READOUT=node_sum,FT_EVAL_INIT=1,MATSIM_MAX_NODE_HOURS=${BUDGET_NODE_HOURS:-0.5}"
  ${AI4S_JOB_WRAP[@]+"${AI4S_JOB_WRAP[@]}"} "${STAGE_DIR}/monitor_finetune.sh")
if [[ "${SUBMIT_TRAINING:-0}" == 1 ]]; then
  : "${ACCOUNT:?set ACCOUNT via campaign launcher}"
  if [[ "${BUDGET_RESERVED:-0}" != 1 ]]; then
    PYTHONPATH="${STAGE_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" "${MATSIM_PY}" -m campaign_agents reserve \
      "${STAGE_DIR}/../campaign.yaml" --output-dir "${OUTPUT_DIR}" --scope finetune \
      --job "finetune-$(date -u +%Y%m%dT%H%M%S)" --node-hours "${BUDGET_NODE_HOURS:-0.5}"
  fi
  job_id="$("${CMD[@]}")"
  echo "submitted job ${job_id}"
  cat > "${DEST}/handoff.env" <<ENV
# Written when the job is submitted; coordinator still waits for the checkpoint before completing this stage.
FT_MODEL_NAME=\${FT_MODEL_NAME:-mag}
export MATSIM_HYDRAGNN_LOGDIR=${MODELS}/model-\${FT_MODEL_NAME}
export MATSIM_HYDRAGNN_CHECKPOINT=ft_model.pk
export MATSIM_FT_DATA=${DATA}
ENV
else
  echo "Fine-tune submission (requires stage approval; dry-run):"
  printf '  %q' "${CMD[@]}"; echo
  cat > "${DEST}/handoff.env" <<ENV
# Candidate path only; qualification is gated on the actual checkpoint artifact.
FT_MODEL_NAME=\${FT_MODEL_NAME:-mag}
export MATSIM_HYDRAGNN_LOGDIR=${MODELS}/model-\${FT_MODEL_NAME}
export MATSIM_HYDRAGNN_CHECKPOINT=ft_model.pk
export MATSIM_FT_DATA=${DATA}
ENV
fi
echo "finetune handoff prepared: ${DEST}/handoff.env"
