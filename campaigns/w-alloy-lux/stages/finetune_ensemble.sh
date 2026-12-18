#!/usr/bin/env bash
# Stage finetune_ensemble: the 10-member AL ensemble (owner, 2026-12-08), trained with the engine's Lux fine-tune job
# (deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh, engine #173): one magnetic-2 variant per member, 8 per node,
# each with its own bootstrap training set and seed through FT_VARIANT_ENV_DIR, no per-variant evaluation (FT_SKIP_EVAL).
#   member 0 = full training set (the reference member, the one stage 12 qualifies); members 1..N-1 = structure-grouped
#   bootstrap resamples (bootstrap_training_sets.py; seed = member index).
# Members differ by seed AND data, so their force disagreement (the AL acquisition score) is not just seed noise.
# The physics stages use ONE model: the qualified member 0. The ensemble is only for AL frame selection.
# Default = plan. BUILD=1 builds the bootstrap sets (CPU) and the per-member env files. The 15-minute node-jobs are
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
    "${MATSIM_PY}" -I -c '
import hashlib,json,pathlib,sys
data,sets,n=pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]),int(sys.argv[3])
record=json.loads((sets/"bootstrap.json").read_text())
for name,key in (("train.extxyz","source_sha256"),("validation.extxyz","validation_sha256")):
    if hashlib.sha256((data/name).read_bytes()).hexdigest()!=record.get(key):
        sys.exit("BLOCKED: stale ensemble data; use a fresh round output directory")
if len(record["members"])!=n: sys.exit("BLOCKED: ensemble size changed; use a fresh round output directory")
' "${DATA}" "${SETS}" "${N}"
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
jobs=()
ai4s_job_wrap finetune_ensemble
echo "Ensemble fine-tune: ${N} members, 8 per Lux node (one GPU each), ${FT_WALLTIME:-04:00:00} per node-job:"
for ((first = 0; first < N; first += 8)); do
  variants=""
  for ((m = first; m < N && m < first + 8; m++)); do variants+="m${m}:${SW}:2 "; done
  CMD=(sbatch --parsable -A "${ACCOUNT:-}" -p "${PARTITION:-batch}" -N 1 --gpus-per-node="${GPUS_PER_NODE:-8}" -t "${FT_WALLTIME:-04:00:00}"
    -J "${SLURM_JOB_PREFIX:-walloy}-ensemble-${first}" -o "${DEST}/%x-${first}-%j.out" -e "${DEST}/%x-${first}-%j.err"
    --export="ALL,PROJECT_ROOT=${MATSIM_AGENTS_REPO},FT_DATA=${SETS}/member-0,FT_INIT=${INIT},FT_OUT=${DEST}/models,FT_VARIANT_ENV_DIR=${ENVS},FT_SKIP_EVAL=1,FT_VARIANTS=${variants% },FT_MAGNETIC_ELEMENTS=${MAG_EL},FT_READOUT=node_sum,MATSIM_MAX_NODE_HOURS=0.25"
    ${AI4S_JOB_WRAP[@]+"${AI4S_JOB_WRAP[@]}"} "${STAGE_DIR}/monitor_finetune.sh")
  if [[ "${SUBMIT_TRAINING:-0}" == 1 ]]; then
    : "${ACCOUNT:?set ACCOUNT via campaign launcher}"
    job_id="$("${CMD[@]}")"
    jobs+=("${job_id}")
    echo "submitted job ${job_id} for members ${first}-$((m < N ? m : N - 1))"
  else
    printf '  %q' "${CMD[@]}"; echo
  fi
done
echo "  ($(( (N + 7) / 8 )) node-jobs; dry run first with FT_DRY_RUN=1.)"
{
  echo "# Written by stages/finetune_ensemble.sh: the ${N} AL ensemble members. Source before an AL run."
  echo "export AL_CHECKPOINT=ft_model.pk"
  for ((m = 0; m < N; m++)); do echo "export AL_MODEL_${m}=${DEST}/models/model-m${m}"; done
} > "${DEST}/ensemble.env"
if [[ "${SUBMIT_TRAINING:-0}" == 1 ]]; then
  printf '%s\n' "${jobs[@]}" > "${DEST}/submitted-jobs.txt"
  echo "finetune_ensemble submitted: ${DEST}/submitted-jobs.txt"
else
  echo "finetune_ensemble plan done: ${DEST}/ensemble.env (member checkpoints are still required)"
fi
