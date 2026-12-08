#!/bin/bash
#SBATCH -J walloy-ft-ensemble
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 04:00:00
#SBATCH -N 1
#SBATCH -p batch
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
# W-alloy AL ensemble fine-tune on one Lux node: up to 8 members, one GPU each, each with its own training set and seed.
# The engine job (deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh) takes one FT_DATA and FT_SEED for every variant,
# so it cannot pack ensemble members; this job runs the same engine trainer with the same campaign settings
# (formation labels, node_sum readout, magnetic 2 moment-size head) per member. No evaluation: stage 12 qualifies member 0.
# Rendered and printed by stages/finetune_ensemble.sh; submitted only after approval.
#
# Env: PROJECT_ROOT (engine checkout at the pin), FT_SETS (bootstrap dir with member-<m>/), FT_MEMBERS ("0 1 ... 7"),
#   FT_INIT, FT_OUT (models/), FT_MAGNETIC_ELEMENTS (Cr), FT_STRESS_WEIGHT (1.0). Optional, as the engine job:
#   FT_EPOCHS 60, FT_LR 1e-4, FT_BATCH 8, FT_STRATEGY unfrozen, FT_MAX_NEIGHBOURS 80, FT_MAGNETIC_CUTOFF 4.5,
#   FT_MOMENT_WEIGHT 1.0, FT_MAGNETIC_SIGN_THRESHOLD 0.1, FT_HEAD_ACTIVATION/FT_BACKBONE_ACTIVATION silu,
#   FT_ENERGY_WEIGHT / FT_FORCE_WEIGHT / FT_WARMUP_FRAC (unset = engine default; the HPO agent sets them), FT_DRY_RUN=1.
set -euo pipefail
REPO="${PROJECT_ROOT:?export PROJECT_ROOT (engine checkout)}"
cd "${REPO}"
SETS=${FT_SETS:?set FT_SETS}; INIT=${FT_INIT:?set FT_INIT}; OUT=${FT_OUT:?set FT_OUT}
read -r -a MEMBERS <<< "${FT_MEMBERS:?set FT_MEMBERS (member indices, at most 8)}"
(( ${#MEMBERS[@]} >= 1 && ${#MEMBERS[@]} <= 8 )) || { echo "FT_MEMBERS: 1 to 8 members per node" >&2; exit 2; }
read -r -a MAG_ELEMENTS <<< "${FT_MAGNETIC_ELEMENTS:-Cr}"
for m in "${MEMBERS[@]}"; do
  d="${SETS}/member-${m}"
  for f in train.extxyz train.extxyz.manifest.json references/manifest.json summary.json; do
    [[ -e "${d}/${f}" ]] || { echo "missing ${d}/${f}" >&2; exit 2; }
  done
  [[ "${FT_PER_MEMBER_ENV:-0}" != 1 || -f "${d}/trial.env" ]] || { echo "missing ${d}/trial.env" >&2; exit 2; }
  grep -q '"moment_head": true' "${d}/summary.json" || { echo "${d}: not built with --moment-head" >&2; exit 2; }
done
mkdir -p "${OUT}"

source /sw/lux/init/profile
module reset
module load rocm/7.14.0 gcc/14.4.0 mpich/5.0.1 miniforge3/26.3.2-3
source "${REPO}/deployments/common/hydragnn-env.sh"
hydragnn_export_pythonpath
export PYTHONPATH="${REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export MIOPEN_USER_DB_PATH=/tmp/miopen-${SLURM_JOB_ID:-local}; mkdir -p "${MIOPEN_USER_DB_PATH}"
PY="${REPO}/.venv/bin/python"

optional=()
[[ -n "${FT_ENERGY_WEIGHT:-}" ]] && optional+=(--energy-weight "${FT_ENERGY_WEIGHT}")
[[ -n "${FT_FORCE_WEIGHT:-}" ]] && optional+=(--force-weight "${FT_FORCE_WEIGHT}")
[[ -n "${FT_WARMUP_FRAC:-}" ]] && optional+=(--warmup-frac "${FT_WARMUP_FRAC}")
[[ "${FT_DRY_RUN:-0}" == 1 ]] && optional+=(--dry-run)

member() {
  local m=$1 d="${SETS}/member-$1" model="${OUT}/member-$1/model-mag" extra=()
  mkdir -p "${OUT}/member-${m}"
  # HPO trials (FT_PER_MEMBER_ENV=1): each member's settings come from its own trial.env, in a subshell.
  if [[ "${FT_PER_MEMBER_ENV:-0}" == 1 ]]; then
    # shellcheck disable=SC1091
    source "${d}/trial.env"
    optional=()
    [[ -n "${FT_ENERGY_WEIGHT:-}" ]] && optional+=(--energy-weight "${FT_ENERGY_WEIGHT}")
    [[ -n "${FT_FORCE_WEIGHT:-}" ]] && optional+=(--force-weight "${FT_FORCE_WEIGHT}")
    [[ -n "${FT_WARMUP_FRAC:-}" ]] && optional+=(--warmup-frac "${FT_WARMUP_FRAC}")
    [[ "${FT_DRY_RUN:-0}" == 1 ]] && optional+=(--dry-run)
  fi
  [[ -f "${d}/validation.extxyz" ]] && extra+=(--validation-dataset "${d}/validation.extxyz")
  srun -N 1 -n 1 -c 8 --gpus-per-task=1 --exact \
    "${PY}" -m matsim_agents.backends.mlip.training.finetune_hydragnn_newhead \
      --dataset "${d}/train.extxyz" --elemental-reference-manifest "${d}/references/manifest.json" \
      --energy-labels formation --readout "${FT_READOUT:-node_sum}" --strategy "${FT_STRATEGY:-unfrozen}" \
      --max-neighbours "${FT_MAX_NEIGHBOURS:-80}" \
      --head-activation "${FT_HEAD_ACTIVATION:-silu}" --backbone-activation "${FT_BACKBONE_ACTIVATION:-silu}" \
      --gfm-logdir "${INIT}" --output-dir "${model}" \
      --epochs "${FT_EPOCHS:-60}" --lr "${FT_LR:-1e-4}" --batch-size "${FT_BATCH:-8}" --seed "${FT_SEED:-${m}}" \
      --stress-weight "${FT_STRESS_WEIGHT:-1.0}" \
      --magnetic-cutoff "${FT_MAGNETIC_CUTOFF:-4.5}" --magnetic-elements "${MAG_ELEMENTS[@]}" \
      --magnetic-moment-head --magnetic-induced-moments \
      --magnetic-sign-threshold "${FT_MAGNETIC_SIGN_THRESHOLD:-0.1}" --moment-size-weight "${FT_MOMENT_WEIGHT:-1.0}" \
      "${optional[@]}" "${extra[@]}" > "${OUT}/member-${m}/train.log" 2>&1
}

echo "[W-alloy ensemble fine-tune] $(date) job ${SLURM_JOB_ID:-N/A}: members ${MEMBERS[*]} from ${SETS}"
declare -A PIDS=()( member "${m}" )
for m in "${MEMBERS[@]}"; do member "${m}" & PIDS[${m}]=$!; done
status=0
for m in "${!PIDS[@]}"; do
  if wait "${PIDS[${m}]}"; then echo "[$(date)] member ${m}: done"; else echo "[$(date)] member ${m}: FAILED"; status=1; fi
done
exit "${status}"
