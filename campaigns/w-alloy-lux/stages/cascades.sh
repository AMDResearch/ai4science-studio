#!/usr/bin/env bash
# Stage cascades (stage 6): PKA spectrum -> MLIP cascade ensemble. EXPLORATORY (unqualified MLIP, NVE drift). Preview only here:
# renders the config and runs `matsim-agents run` (no dispatch). Launching the ensemble is `resume --dispatch` after approval.
# Exit 3: pka_spectra output missing. Exit 4: HydraGNN weights not configured (model identity needs the files).
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
require_qualified_model
mkdir -p "${OUTPUT_DIR}/logs" "${OUTPUT_DIR}/cascades"
SPEC="${CASCADE_SPECTRUM_FILE:-$(ls "${OUTPUT_DIR}"/radiation/*pka*spectrum*.json 2>/dev/null | head -1 || true)}"
if [[ -z "${SPEC}" || ! -f "${SPEC}" ]]; then echo "FAIL: no PKA spectrum file (set CASCADE_SPECTRUM_FILE or run pka_spectra)"; exit 3; fi
: "${MATSIM_HYDRAGNN_LOGDIR:?}" "${MATSIM_HYDRAGNN_CHECKPOINT:?}" || exit 4
[[ -d "${MATSIM_HYDRAGNN_LOGDIR}" ]] || { echo "FAIL: MATSIM_HYDRAGNN_LOGDIR missing"; exit 4; }
CFG="${OUTPUT_DIR}/cascades/cascade.yaml"
export STAGE_DIR OUT="${CFG}"
A="${LATTICE_A:-3.17}" SPEC="${SPEC}" "${MATSIM_PY}" -c '
import json, os, pathlib
from matsim_agents.backends.mlip.config import HydraGNNConfig
lg, ck = os.environ["MATSIM_HYDRAGNN_LOGDIR"], os.environ["MATSIM_HYDRAGNN_CHECKPOINT"]
ident = HydraGNNConfig(logdir=lg, checkpoint=ck, inference_head="OMat24", max_neighbours=80, spin=1.0).model_identifier()
t = pathlib.Path(os.environ["STAGE_DIR"], "..", "config", "cascade-mlip-lux.yaml").read_text()
for k, v in {"LATTICE_A": os.environ["A"], "SPECTRUM_FILE": json.dumps(os.environ["SPEC"]), "MODEL_IDENTITY": json.dumps(ident),
             "LOGDIR": json.dumps(lg), "CHECKPOINT": json.dumps(ck)}.items():
    t = t.replace(f"@@{k}@@", v)
pathlib.Path(os.environ["OUT"]).write_text(t)' 
matsim_agents run "${CFG}" 2>&1 | tee "${OUTPUT_DIR}/logs/cascade-preview.log"
echo "cascades (preview only, exploratory): ${CFG}; no ensemble dispatched"
