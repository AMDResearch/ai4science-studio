#!/usr/bin/env bash
# Stage pka_spectra: execute SPECTRA-PKA on the inputs staged by radiation_inputs, then parse and validate the output.
# Login node, CPU only (SPECTRA-PKA is a 1-node, no-GPU job; local mode, timeout from the campaign config).
#   1. Requires ${OUTPUT_DIR}/radiation/spectra-pka-campaign.yaml (written by radiation_inputs).
#   2. `external spectra-pka run --execute` (run + parse + validate), then `status` and `import`.
# Exit 0: PKA spectra produced.  Exit 3: radiation_inputs not run.  Exit 5: executable missing.  Exit 1: run/parse failed.
# Env PKA_SPECTRUM_FILE (optional): a reaction-labelled engine PKASpectrum JSON; skips SPECTRA-PKA (exit 2: file unusable).
# NOTE: results are NOT_VALIDATED; the neutron spectrum is the unvalidated OpenMC 3D EU-DEMO sector model (or the 1D slab).
set -uo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
mkdir -p "${OUTPUT_DIR}/logs"
LOGS="${OUTPUT_DIR}/logs"; CFG="${OUTPUT_DIR}/radiation/spectra-pka-campaign.yaml"

if [[ -s "${OUTPUT_DIR}/radiation/pka-spectrum.json" \
   && -s "${OUTPUT_DIR}/radiation/pka-spectrum-reaction.json" \
   && -s "${OUTPUT_DIR}/radiation/pka-spectrum-cascade.json" ]]; then
  "${MATSIM_PY}" - "${OUTPUT_DIR}/radiation" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for name in ("pka-spectrum.json", "pka-spectrum-reaction.json", "pka-spectrum-cascade.json"):
    json.loads((root / name).read_text())
print(f"PKA SPECTRA: reusing completed, structurally readable bundle in {root}; provenance is retained")
PY
  exit $?
fi

# PKA_SPECTRUM_FILE: use your own reaction-labelled PKA spectrum; SPECTRA-PKA, OpenMC and radiation_inputs are not needed.
if [ -n "${PKA_SPECTRUM_FILE:-}" ]; then
  [ -f "${PKA_SPECTRUM_FILE}" ] || { echo "FAIL: PKA_SPECTRUM_FILE not found: ${PKA_SPECTRUM_FILE}"; exit 3; }
  "${MATSIM_PY}" "${STAGE_DIR}/import_pka_spectrum.py" "${PKA_SPECTRUM_FILE}" "${OUTPUT_DIR}/radiation" || exit $?
  echo "PKA SPECTRA: SUPPLIED (${PKA_SPECTRUM_FILE}); SPECTRA-PKA was not run"
  exit 0
fi
export SPECTRA_PKA_EXECUTABLE_PATH="${SPECTRA_PKA_EXECUTABLE_PATH:-${PROJECT_ROOT}/.hpc-build/lux/SPECTRA-PKA/spectra-pka}"

if [ ! -f "${CFG}" ]; then
  echo "FAIL: ${CFG} not found; run the radiation_inputs stage first (it must end with 'RADIATION INPUTS: STAGED')"; exit 3
fi
if [ ! -x "${SPECTRA_PKA_EXECUTABLE_PATH}" ]; then
  echo "FAIL: SPECTRA-PKA executable not found: ${SPECTRA_PKA_EXECUTABLE_PATH}"; exit 5
fi
export COLUMNS=100000   # the CLI prints JSON through rich; avoid line wrapping inside strings
echo "Running SPECTRA-PKA (config ${CFG})"
started="$(date +%s)"
rc=0
matsim_agents external spectra-pka run -c "${CFG}" --execute > "${LOGS}/spectra-pka-run.json" 2> "${LOGS}/spectra-pka-run.err" || rc=$?
printf '%s %s %s %s\n' "${started}" "$(date +%s)" "${rc}" "${LOGS}/spectra-pka-run.err" > "${LOGS}/spectra-pka-run.timing"
if ((rc)); then
  echo "FAIL: 'spectra-pka run --execute' failed (see ${LOGS}/spectra-pka-run.{json,err}):"
  head -8 "${LOGS}/spectra-pka-run.json" 2>/dev/null; tail -5 "${LOGS}/spectra-pka-run.err"; exit 1
fi
matsim_agents external spectra-pka status -c "${CFG}" > "${LOGS}/spectra-pka-status.json" 2>&1 || true
if ! matsim_agents external spectra-pka import -c "${CFG}" > "${LOGS}/spectra-pka-import.json" 2> "${LOGS}/spectra-pka-import.err"; then
  echo "FAIL: 'spectra-pka import' could not parse the output (see ${LOGS}/spectra-pka-import.{json,err})"; exit 1
fi
"${MATSIM_PY}" - "${LOGS}/spectra-pka-run.json" "${LOGS}/spectra-pka-import.json" <<'PY'
import json, sys
run = json.load(open(sys.argv[1])); imp = json.load(open(sys.argv[2]))
print("SPECTRA-PKA run status:", run["status"], "| run_dir:", run["run_dir"])
print("import status:", imp["status"], "| numerical validation:", imp["numerical_validation"])
for k, v in sorted((imp.get("species_probabilities") or {}).items(), key=lambda kv: -kv[1])[:8]:
    print(f"  PKA species {k}: {v:.4f}")
PY
[ $? -eq 0 ] || { echo "FAIL: could not read the run/import JSON (see ${LOGS}/spectra-pka-{run,import}.json)"; exit 1; }
# Cascade-ready files (see export_pka_spectrum.py): pka-spectrum.json (elastic channel; approximation and dropped entries
# written next to it), -reaction.json (labelled, for build-sources) and -cascade.json (labelled, reaction_products, the
# non-yield rates zeroed; the cascade input on engines with `kinetics write-yields`).
NEUTRON_SPECTRUM_FILE="${NEUTRON_SPECTRUM_FILE:-}" "${MATSIM_PY}" "${STAGE_DIR}/export_pka_spectrum.py" "${CFG}" "${OUTPUT_DIR}/radiation/pka-spectrum.json" \
  || { echo "FAIL: could not write the cascade PKA spectrum"; exit 1; }
echo "PKA SPECTRA: PRODUCED (NOT_VALIDATED; spectrum from the unvalidated OpenMC model)"
exit 0
