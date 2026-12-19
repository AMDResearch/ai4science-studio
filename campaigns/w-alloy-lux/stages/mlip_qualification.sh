#!/usr/bin/env bash
# Stage mlip_qualification: pass/fail physics qualification of the HydraGNN model against PBE before
# any MLIP stage uses it (host_properties, alloy_sro_mc, cascades, defect_neb_mlip).
# Per crystal the engine's scripts/diagnostics/mlip_physics_eval.py computes a0, B, Cij, phonons and
# QHA alpha(T) against benchmarks/refractory_physics/pbe.yaml. scripts/diagnostics/
# mlip_qualification_gate.py then applies the engine's limits (benchmarks/refractory_physics/
# gate.yaml): a within 1%, B/Cij within 15-20%, alpha(300 K) within 25%, dynamically stable
# phonons, stress-energy consistency. With MATSIM_HYDRAGNN_GATE=1 it also needs the HydraGNN
# extensivity gate. The limits are engine physics; Studio only selects the model and the crystals.
#
# Default: print the commands (plan). RUN=1 evaluates (CPU, fp64; about 1-2 h per crystal with QHA) and
# exits 1 if the model does not qualify. Needs MATSIM_HYDRAGNN_LOGDIR. CRYSTALS overrides the list.
# Exit 3: the engine checkout predates the gate (the pin must include mlip_qualification_gate.py).
set -euo pipefail
# The environment names the candidate (source a finetune handoff.env); current-model.env must not override it.
export MATSIM_QUALIFYING_CANDIDATE=1
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
GATE_PY=scripts/diagnostics/mlip_qualification_gate.py
EVAL_PY=scripts/diagnostics/mlip_physics_eval.py
REF=benchmarks/refractory_physics/pbe.yaml
for f in "${GATE_PY}" "${EVAL_PY}" "${REF}" benchmarks/refractory_physics/gate.yaml; do
  [[ -f "${f}" ]] || { echo "engine checkout has no ${f}; this stage needs an engine pin that includes the qualification gate" >&2; exit 3; }
done
# Lattice constants are the PBE starting points; the evaluation relaxes the cell.
CRYSTALS="${CRYSTALS:-W:bcc:3.184 Ta:bcc:3.319 Mo:bcc:3.163 V:bcc:2.997 Cr:bcc:2.846 Hf:hcp:3.2027:1.5814}"
DEST="${OUTPUT_DIR}/mlip-qualification"
mkdir -p "${DEST}" "${OUTPUT_DIR}/logs"
LOGDIR="${MATSIM_HYDRAGNN_LOGDIR:-/unset-for-plan}"
# The same block the stages verify against (_common.sh eval_mlip_config): spin 1.0 for pretrained branch-7, the head's own
# for a fine-tuned model; the checkpoint must be a fixed file. The crystals carry per-site moments, so no element list.
eval_mlip_config "${DEST}/mlip-eval.yaml"
# A model with magnetic-moment inputs (engine #102/#144) is qualified with Cr antiferromagnetic, the state of the
# PBE B and Cij references, against benchmarks/refractory_physics/gate-magnetic.yaml (same limits; Cr a_A skipped
# because pbe.yaml's a is NM). CR_AFM_MOMENT (muB) is required then: it is physics. Unset, it is the Cr moment of the
# training set's DFT reference state (MATSIM_FT_DATA/eval-crystals.txt, written by stages/finetune.sh handoff.env).
PHYS_THR=benchmarks/refractory_physics/gate.yaml
if [[ "$(campaign_model_is_magnetic)" == 1 ]]; then
  [[ -n "${CR_AFM_MOMENT:-}" ]] || CR_AFM_MOMENT="$("${MATSIM_PY}" "${STAGE_DIR}/apply_mlip_model.py" --describe \
    | "${MATSIM_PY}" -I -c 'import json,sys;m=json.load(sys.stdin).get("moments") or {};print(m.get("Cr",""))')"
  : "${CR_AFM_MOMENT:?the model takes magnetic-moment inputs: set CR_AFM_MOMENT (muB, the DFT AFM moment of bcc Cr)}"
  PHYS_THR=benchmarks/refractory_physics/gate-magnetic.yaml
  [[ -f "${PHYS_THR}" ]] || { echo "engine checkout has no ${PHYS_THR}" >&2; exit 3; }
  c2=""; for c in ${CRYSTALS}; do [[ "${c%%:*}" == Cr && "${c}" != *afm=* ]] && c="${c}:afm=${CR_AFM_MOMENT}"; c2+="${c2:+ }${c}"; done
  CRYSTALS="${c2}"
  echo "magnetic model: Cr evaluated AFM (${CR_AFM_MOMENT} muB), limits ${PHYS_THR}"
fi
cargs=(); els=(); eargs=()
for c in ${CRYSTALS}; do cargs+=(--crystal "${c}"); els+=(--element "${c%%:*}"); eargs+=(--element "${c%%:*}"); done
eval_cmd=("${MATSIM_PY}" "${EVAL_PY}" --mlip-config "${DEST}/mlip-eval.yaml" "${cargs[@]}" --reference "${REF}" --out "${DEST}/physics-eval.json")
ext=()
ext_cmds=()
if [[ "${MATSIM_HYDRAGNN_GATE:-0}" == 1 ]]; then
  for c in ${CRYSTALS}; do
    IFS=: read -r el lat a rest <<<"${c}"
    # The crystal's magnetic state (last field nm|fm=M|afm=M, as in mlip_physics_eval --crystal) is the gate's
    # --magnetic (engine #149), so the gate evaluates the same state as the physics eval; a c/a field is not one.
    mag=""; [[ "${rest##*:}" =~ ^(nm|fm=.+|afm=.+)$ ]] && mag="${rest##*:}"
    # hcp c/a (the field after A) goes to the gate too, so both evaluate the same cell; gates without
    # --c-over-a (before engine #153) cannot build hcp cells at all.
    coa=""; [[ "${lat}" == hcp && "${rest%%:*}" =~ ^[0-9.]+$ ]] && grep -q -- '"--c-over-a"' scripts/diagnostics/hydragnn_extensivity_gate.py && coa="${rest%%:*}"
    ext_cmds+=("${MATSIM_PY} scripts/diagnostics/hydragnn_extensivity_gate.py --logdir ${LOGDIR} --element ${el} --lattice ${lat} --a ${a} ${coa:+--c-over-a ${coa} }${mag:+--magnetic ${mag} }${MATSIM_HYDRAGNN_TEST_SPLIT:+--test-split ${MATSIM_HYDRAGNN_TEST_SPLIT} }--out ${DEST}/extensivity-${el}.json")
  done
  ext=(--extensivity "${DEST}/extensivity-W.json")
fi
gate_cmd=("${MATSIM_PY}" "${GATE_PY}" --physics-eval "${DEST}/physics-eval.json" --thresholds "${PHYS_THR}" "${ext[@]}" "${els[@]}" --out "${DEST}/qualification.json")
# The record ties the verdict to the SHA-256 of the model files; every MLIP stage verifies it
# (require_qualified_model in _common.sh). Needs the engine's mlip_qualify.py and the extensivity
# report of every crystal, so MATSIM_HYDRAGNN_GATE=1 is required for a record.
QUALIFY_PY=scripts/diagnostics/mlip_qualify.py
record_cmd=()
if [[ "${MATSIM_HYDRAGNN_GATE:-0}" == 1 && -f "${QUALIFY_PY}" ]]; then
  espec=(); for c in ${CRYSTALS}; do espec+=("${DEST}/extensivity-${c%%:*}.json:${c%%:*}"); done
  record_cmd=("${MATSIM_PY}" "${QUALIFY_PY}" run --mlip-config "${DEST}/mlip-eval.yaml" --physics-thresholds "${PHYS_THR}" --physics "${DEST}/physics-eval.json" --extensivity "${espec[@]}" "${eargs[@]}" --out "${DEST}/model-qualification.json")
fi
if [[ "${RUN:-0}" != 1 ]]; then
  echo "plan (RUN=1 to execute):"
  for e in "${ext_cmds[@]}"; do echo "  ${e}"; done
  printf '  %q' "${eval_cmd[@]}"; echo
  printf '  %q' "${gate_cmd[@]}"; echo
  [[ ${#record_cmd[@]} -gt 0 ]] && { printf '  %q' "${record_cmd[@]}"; echo; }
  echo "  ${STAGE_DIR}/check_vacancy_migration.py --mlip-config ${DEST}/mlip-eval.yaml --a <model W a> --out ${DEST}/vacancy-migration.json"
  exit 0
fi
[[ -d "${LOGDIR}" ]] || { echo "set MATSIM_HYDRAGNN_LOGDIR to the model logdir" >&2; exit 2; }
# The extensivity gate exits 1 on failure; record it and let the qualification gate report it.
for e in "${ext_cmds[@]}"; do eval "${e}" 2>&1 | tee -a "${OUTPUT_DIR}/logs/extensivity-gate.log" || true; done
"${eval_cmd[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/physics-eval.log"
"${gate_cmd[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/qualification.log"
# Bulk properties cannot show whether a vacancy is a minimum of the model: hop one, at the model's own a.
# A lattice constant from an unconverged relaxation leaves cell stress that keeps the endpoint forces up.
A_W="$("${MATSIM_PY}" -I -c 'import json,sys
eq=json.load(open(sys.argv[1]))["crystals"]["W"]["equilibrium"]
sys.exit("FAIL: W relaxation in physics-eval.json did not converge; no lattice constant for the vacancy check") if not eq.get("relax_converged") else print(eq["a_A"])' "${DEST}/physics-eval.json")"
"${MATSIM_PY}" "${STAGE_DIR}/check_vacancy_migration.py" --mlip-config "${DEST}/mlip-eval.yaml" --a "${A_W}" \
  ${VACANCY_MIGRATION_WINDOW:+--window ${VACANCY_MIGRATION_WINDOW}} ${VACANCY_MIGRATION_FMAX:+--fmax ${VACANCY_MIGRATION_FMAX}} --production-unless-test "${MATSIM_UNQUALIFIED_INTEGRATION_TEST:-0}" --out "${DEST}/vacancy-migration.json" \
  2>&1 | tee "${OUTPUT_DIR}/logs/vacancy-migration.log"
# The physics gate and the model record both have to pass; only the record is what the stages check.
if [[ ${#record_cmd[@]} -gt 0 ]]; then
  "${record_cmd[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/model-qualification.log"
  "${MATSIM_PY}" "${STAGE_DIR}/check_vacancy_migration.py" --attach-record "${DEST}/model-qualification.json" --evidence "${DEST}/vacancy-migration.json"
  # Passed (a failure exits above): this model becomes the one every later stage uses.
  {
    echo "# Written by stages/mlip_qualification.sh for the model that passed; sourced by _common.sh. Do not edit."
    for v in MATSIM_HYDRAGNN_LOGDIR MATSIM_HYDRAGNN_CHECKPOINT MATSIM_HYDRAGNN_NEWHEAD MATSIM_HYDRAGNN_MAX_NEIGHBOURS MATSIM_FT_DATA MATSIM_MLIP_MAGNETIC_MOMENTS; do
      if [[ -n "${!v:-}" ]]; then printf 'export %s=%q\n' "${v}" "${!v}"; fi
    done
  } > "${CURRENT_MODEL_ENV}.tmp"
  mv "${CURRENT_MODEL_ENV}.tmp" "${CURRENT_MODEL_ENV}"
  echo "qualified branch candidate recorded; campaign-wide promotion is reserved for the pooled-cycle model"
else
  echo "WARNING: no model record written (needs MATSIM_HYDRAGNN_GATE=1 and the engine's mlip_qualify.py); MLIP stages will refuse to run" >&2
fi
