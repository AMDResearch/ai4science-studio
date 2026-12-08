#!/usr/bin/env bash
# Stage finetune_ensemble: the 10-member AL ensemble (owner, 2026-12-08). Same engine trainer and campaign settings as
# stages/finetune.sh (finetune_hydragnn_newhead, formation labels, node_sum, the magnetic-2 moment-size-head variant),
# trained ENSEMBLE_SIZE times with different seeds and bootstrap training sets, 8 members per Lux node
# (deployments-lux/campaigns/finetune-ensemble/ft_ensemble_job.sbatch):
#   member 0 = full training set (the reference member, the one stage 12 qualifies), members 1..N-1 = structure-grouped
#   bootstrap resamples (bootstrap_training_sets.py; seed = member index).
# Members differ by seed AND data, so their force disagreement (the AL acquisition score) is not just seed noise.
# The physics stages (13-29) use ONE model: the qualified member 0. Ththe sbatch lines (never submits: each node-job is
# ~4 hets (CPU, BUILD=1) and prints one sbatch line per member (never submits:
# each training job is 1 Lux node, ~4 h, and needs approval). Writes ensemble.env with AL_MODEL_0..N-1 for al.yaml.
#
# Inputs: FT_DATA (required) the finetune_training_set.py output (stages/finetune.sh BUILD=1 writes ${OUTPUT_DIR}/finetune/data),
#   FT_INIT (default MATSIM_HYDRAGNN_LOGDIR), ENSEMBLE_SIZE (default 10), FT_STRESS_WEIGHT (default 1.0; tuned by the HPO agent),
#   FT_MAGNETIC_ELEMENTS (default Cr). Other FT_* (FT_LR, FT_EPOCHS, FT_BATCH, ...) pass through to the engine job.
# Exit: 2 bad input, 3 FT_DATA missing, 5 ENSEMBLE_SIZE < 2, 6 engine lacks the job.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
JOB="${LUX_DIR}/campaigns/finetune-ensemble/ft_ensemble_job.sbatch"
for f in src/matsim_agents/backends/mlip/training/finetune_hydragnn_newhead.py deployments/common/hydragnn-env.sh; do
  [[ -f "${f}" ]] || { echo "BLOCKED: engine checkout has no ${f}" >&2; exit 6; }
done
DATA="${FT_DATA:-${OUTPUT_DIR}/finetune/data}"
[[ -f "${DATA}/train.extxyz" && -f "${DATA}/train.extxyz.manifest.json" ]] \
  || { echo "FAIL: ${DATA}/train.extxyz (+ .manifest.json) missing; run stages/finetune.sh with BUILD=1 first" >&2; exit 3; }
N="${ENSEMBLE_SIZE:-10}"
[[ "${N}" =~ ^[0-9]+$ && "${N}" -ge 2 ]] || { echo "FAIL: ENSEMBLE_SIZE=${N}; ensemble UQ needs at least 2 members" >&2; exit 5; }
INIT="${FT_INIT:-${MATSIM_HYDRAGNN_LOGDIR:-}}"
[[ -n "${INIT}" ]] || { echo "FAIL: set FT_INIT or MATSIM_HYDRAGNN_LOGDIR (branch-7 logdir)" >&2; exit 2; }
SW="${FT_STRESS_WEIGHT:-1.0}"
MAG_EL="${FT_MAGNETIC_ELEMENTS:-Cr}"
DEST="${OUTPUT_DIR}/finetune-ensemble"
SETS="${DEST}/data"
mkdir -p "${DEST}" "${OUTPUT_DIR}/logs"
if [[ "${BUILD:-0}" == 1 ]]; then
  "${MATSIM_PY}" -I "${STAGE_DIR}/bootstrap_training_sets.py" "${DATA}" "${N}" "${SETS}" \
    2>&1 | tee "${OUTPUT_DIR}/logs/finetune-ensemble-bootstrap.log"
elif [[ ! -f "${SETS}/bootstrap.json" ]]; then
  echo "plan: bootstrap sets (BUILD=1 builds them): ${MATSIM_PY} -I ${STAGE_DIR}/bootstrap_training_sets.py ${DATA} ${N} ${SETS}"
fi
echo "Ensemble fine-tune: ${N} members, 8 per Lux node (one GPU each), ~4 h per node-job (not submitted; needs approval):"
for ((first = 0; first < N; first += 8)); do
  members="$(seq -s ' ' "${first}" "$(( first + 8 < N ? first + 7 : N - 1 ))")"
  printf '  PROJECT_ROOT=%q FT_SETS=%q FT_MEMBERS=%q FT_INIT=%q FT_OUT=%q \\\n' \
    "${MATSIM_AGENTS_REPO}" "${SETS}" "${members}" "${INIT}" "${DEST}/models"
  printf '    FT_STRESS_WEIGHT=%q FT_MAGNETIC_ELEMENTS=%q sbatch -A <account> -o %q -e %q %q\n' \
    "${SW}" "${MAG_EL}" "${DEST}/%x-%j.out" "${DEST}/%x-%j.err" "${JOB}"
done
echo "  ($(( (N + 7) / 8 )) node-jobs; dry run first with FT_DRY_RUN=1.)"
{
  echo "# Written by stages/finetune_ensemble.sh: the ${N} AL ensemble members (model-mag of each). Source before an AL run."
  echo "export AL_CHECKPOINT=ft_model.pk"
  for ((m = 0; m < N; m++)); do echo "export AL_MODEL_${m}=${DEST}/models/member-${m}/model-mag"; done
} > "${DEST}/ensemble.env"
echo "finetune_ensemble plan done: ${DEST}/ensemble.env (qualify member 0 with stage 12 before it becomes the campaign model)"
