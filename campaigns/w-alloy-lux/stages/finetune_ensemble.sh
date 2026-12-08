#!/usr/bin/env bash
# Stage finetune_ensemble: the 10-member AL ensemble (owner, 2026-12-08), trained with the engine's Lux fine-tune job
# (deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh, engine #173): one magnetic-2 variant per member, 8 per node,
# each with its own bootstrap training set and seed through FT_VARIANT_ENV_DIR, no per-variant evaluation (FT_SKIP_EVAL).
#   member 0 = full training set (the reference member, the one stage 12 qualifies); members 1..N-1 = structure-grouped
#   bootstrap resamples (bootstrap_training_sets.py; seed = member index).
# Members differ by seed AND data, so their force disagreement (the AL acquisition score) is not just seed noise.
# The physics stages use ONE model: the qualified member 0. The ensemble is only for AL frame selection.
# Default = plan. BUILD=1 builds the bootstrap sets (CPU) and the per-member env files. The node-jobs (~4 h each) are
# printed, never submitted: they need approval. Writes ensemble.env with AL_MODEL_0..N-1 for al.yaml.
#
# Inputs: FT_DATA (default OUTPUT_DIR/finetune/data, from stages/finetune.sh BUILD=1), FT_INIT (default
#   MATSIM_HYDRAGNN_LOGDIR), ENSEMBLE_SIZE (default 10), FT_STRESS_WEIGHT (default 1.0), FT_MAGNETIC_ELEMENTS (default Cr).
#   Other FT_* (FT_LR, FT_EPOCHS, ...) are passed to the engine job; source the HPO agent's best.env to use its settings.
# Exit: 2 bad input, 3 FT_DATA missing, 5 ENSEMBLE_SIZE < 2, 6 engine job lacks FT_VARIANT_ENV_DIR (before #173).
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
JOB=deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh
grep -q FT_VARIANT_ENV_DIR "${JOB}" 2>/dev/null \
  || { echo "BLOCKED: ${JOB} has no FT_VARIANT_ENV_DIR; the engine pin must include ORNL/matsim-agents#173" >&2; exit 6; }
DATA="${FT_DATA:-${OUTPUT_DIR}/finetune/data}"
[[ -f "${DATA}/train.extxyz" && -f "${DATA}/train.extxyz.manifest.json" ]] \
  || { echo "FAIL: ${DATA}/train.extxyz (+ .manifest.json) missing; run stages/finetune.sh with BUILD=1 first" >&2; exit 3; }
N="${ENSEMBLE_SIZE:-10}"
[[ "${N}" =~ ^[0-9]+$ && "${N}" -ge 2 ]] || { echo "FAIL: ENSEMBLE_SIZE=${N}; ensemble UQ needs at least 2 members" >&2; exit 5; }
INIT="${FT_INIT:-${MATSIM_HYDRAGNN_LOGDIR:-}}"
[[ -n "${INIT}" ]] || { echo "FAIL: set FT_INIT or MATSIM_HYDRAGNN_LOGDIR (branch-7 logdir)" >&2; exit 2; }
require_start_model "${INIT}" || exit 8
SW="${FT_STRESS_WEIGHT:-1.0}"
MAG_EL="${FT_MAGNETIC_ELEMENTS:-Cr}"
DEST="${OUTPUT_DIR}/finetune-ensemble"
SETS="${DEST}/data"
ENVS="${DEST}/variant-env"
mkdir -p "${DEST}" "${OUTPUT_DIR}/logs"
if [[ "${BUILD:-0}" == 1 ]]; then
  if step_done "${SETS}"; then
    echo "bootstrap sets ${SETS} already built (.complete); reused"
  else
    step_restart "${SETS}"
    "${MATSIM_PY}" -I "${STAGE_DIR}/bootstrap_training_sets.py" "${DATA}" "${N}" "${SETS}" \
      2>&1 | tee "${OUTPUT_DIR}/logs/finetune-ensemble-bootstrap.log"
    step_complete "${SETS}"
  fi
  mkdir -p "${ENVS}"
  for ((m = 0; m < N; m++)); do
    printf 'export FT_DATA=%q\nexport FT_SEED=%d\n' "${SETS}/member-${m}" "${m}" > "${ENVS}/m${m}.env"
  done
elif [[ ! -f "${SETS}/bootstrap.json" ]]; then
  echo "plan: bootstrap sets and per-member env files (BUILD=1 builds them): ${SETS}, ${ENVS}"
fi
echo "Ensemble fine-tune: ${N} members, 8 per Lux node (one GPU each), ~4 h per node-job (not submitted; needs approval):"
for ((first = 0; first < N; first += 8)); do
  variants=""
  for ((m = first; m < N && m < first + 8; m++)); do variants+="m${m}:${SW}:2 "; done
  printf '  cd %q && FT_DATA=%q FT_INIT=%q FT_OUT=%q FT_VARIANT_ENV_DIR=%q FT_SKIP_EVAL=1 \\\n' \
    "${MATSIM_AGENTS_REPO}" "${SETS}/member-0" "${INIT}" "${DEST}/models" "${ENVS}"
  printf '    FT_VARIANTS=%q FT_MAGNETIC_ELEMENTS=%q FT_READOUT=node_sum sbatch -A <account> -o %q -e %q %q\n' \
    "${variants% }" "${MAG_EL}" "${DEST}/%x-%j.out" "${DEST}/%x-%j.err" "${JOB}"
done
echo "  ($(( (N + 7) / 8 )) node-jobs; dry run first with FT_DRY_RUN=1.)"
{
  echo "# Written by stages/finetune_ensemble.sh: the ${N} AL ensemble members. Source before an AL run."
  echo "export AL_CHECKPOINT=ft_model.pk"
  for ((m = 0; m < N; m++)); do echo "export AL_MODEL_${m}=${DEST}/models/model-m${m}"; done
} > "${DEST}/ensemble.env"
echo "finetune_ensemble plan done: ${DEST}/ensemble.env (qualify member 0 with stage 12 before it becomes the campaign model)"
