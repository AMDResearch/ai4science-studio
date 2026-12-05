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
printf 'mlip:\n  backend: hydragnn\n  logdir: %s\n  device: cpu\n  precision: fp64\n  max_neighbours: %s\n' \
  "${LOGDIR}" "${MATSIM_HYDRAGNN_MAX_NEIGHBOURS:-80}" > "${DEST}/mlip-eval.yaml"
cargs=(); els=()
for c in ${CRYSTALS}; do cargs+=(--crystal "${c}"); els+=(--element "${c%%:*}"); done
eval_cmd=("${MATSIM_PY}" "${EVAL_PY}" --mlip-config "${DEST}/mlip-eval.yaml" "${cargs[@]}" --reference "${REF}" --out "${DEST}/physics-eval.json")
ext=()
if [[ "${MATSIM_HYDRAGNN_GATE:-0}" == 1 ]]; then
  ext_cmd=("${MATSIM_PY}" scripts/diagnostics/hydragnn_extensivity_gate.py --logdir "${LOGDIR}" --element W --lattice bcc --a 3.184 --out "${DEST}/extensivity-gate.json")
  ext=(--extensivity "${DEST}/extensivity-gate.json")
fi
gate_cmd=("${MATSIM_PY}" "${GATE_PY}" --physics-eval "${DEST}/physics-eval.json" "${ext[@]}" "${els[@]}" --out "${DEST}/qualification.json")
if [[ "${RUN:-0}" != 1 ]]; then
  echo "plan (RUN=1 to execute):"
  [[ -n "${ext_cmd+x}" ]] && printf '  %q' "${ext_cmd[@]}" && echo
  printf '  %q' "${eval_cmd[@]}"; echo
  printf '  %q' "${gate_cmd[@]}"; echo
  exit 0
fi
[[ -d "${LOGDIR}" ]] || { echo "set MATSIM_HYDRAGNN_LOGDIR to the model logdir" >&2; exit 2; }
# The extensivity gate exits 1 on failure; record it and let the qualification gate report it.
[[ -n "${ext_cmd+x}" ]] && { "${ext_cmd[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/extensivity-gate.log" || true; }
"${eval_cmd[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/physics-eval.log"
"${gate_cmd[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/qualification.log"
