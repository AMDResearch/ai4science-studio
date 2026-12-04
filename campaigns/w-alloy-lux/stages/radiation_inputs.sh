#!/usr/bin/env bash
# Stage radiation_inputs (guide step 7): SPECTRA-PKA / OpenMC readiness, and input staging when data exist.
# Login node, CPU only. Never builds, downloads or executes SPECTRA-PKA/OpenMC; it only reports and stages.
#
# Exit 0: the SPECTRA-PKA tool is built and invocable (engine `check`: status READY or INPUTS_MISSING). Pending
#         inputs are listed; radiation inputs are staged only when the engine reports READY.
# Exit 5: the tool itself is unusable (no executable, `check` failed): build it with
#         the engine's deployments/lux/setup/build-spectra-pka-lux.sh.
# Honest summary: exit 0 does NOT mean radiation inputs exist. Read the "RADIATION INPUTS:" line.
# Inputs (env): SPECTRA_PKA_EXECUTABLE_PATH (default: the engine .hpc-build/lux build), PKA_DATA_DIRECTORY,
#   NEUTRON_SPECTRUM_FILE, SPECTRA_PKA_CAMPAIGN (default: the engine example), OPENMC_CROSS_SECTIONS.
set -uo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
mkdir -p "${OUTPUT_DIR}/logs"
export SPECTRA_PKA_EXECUTABLE_PATH="${SPECTRA_PKA_EXECUTABLE_PATH:-${PROJECT_ROOT}/.hpc-build/lux/SPECTRA-PKA/spectra-pka}"
CFG="${SPECTRA_PKA_CAMPAIGN:-examples/external/spectra-pka/campaign.yaml}"
CHK="${OUTPUT_DIR}/logs/spectra-pka-check.json"

if [ ! -x "${SPECTRA_PKA_EXECUTABLE_PATH}" ]; then
  echo "FAIL: SPECTRA-PKA executable not found: ${SPECTRA_PKA_EXECUTABLE_PATH}"
  echo "      build it: bash deployments/lux/setup/build-spectra-pka-lux.sh (engine checkout)"
  exit 5
fi
if ! matsim_agents external spectra-pka check -c "${CFG}" > "${CHK}" 2> "${OUTPUT_DIR}/logs/spectra-pka-check.err"; then
  echo "FAIL: 'external spectra-pka check' errored (see ${OUTPUT_DIR}/logs/spectra-pka-check.err):"
  tail -3 "${OUTPUT_DIR}/logs/spectra-pka-check.err"
  echo "      the engine extra 'spectra-pka' (mendeleev) must be installed in MATSIM_PY"
  exit 5
fi
read -r status tool_ok pending < <("${MATSIM_PY}" - "${CHK}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
ok = {c["name"]: c["ok"] for c in d["checks"]}
tool = all(ok.get(n) for n in ("executable_exists", "executable_permission", "invocation"))
pend = ",".join(n for n, v in ok.items() if v is False) or "none"
print(d["status"], "yes" if tool else "no", pend)
PY
)
echo "SPECTRA-PKA: executable ok=${tool_ok}; engine status=${status}; pending checks: ${pending}"
if [ "${tool_ok}" != "yes" ]; then echo "FAIL: SPECTRA-PKA executable is not usable"; exit 5; fi

if "${MATSIM_PY}" -c 'import openmc' 2>/dev/null && [ -n "${OPENMC_CROSS_SECTIONS:-}" ]; then
  echo "OpenMC: python module and OPENMC_CROSS_SECTIONS present"; openmc=yes
else
  echo "OpenMC: NOT AVAILABLE (module and/or OPENMC_CROSS_SECTIONS missing; deployments/lux/setup/build-openmc-lux.sh, not yet run)"; openmc=no
fi

if [ "${status}" = "READY" ]; then
  matsim_agents external spectra-pka prepare -c "${CFG}" 2>&1 | tee "${OUTPUT_DIR}/logs/spectra-pka-prepare.log"
  echo "RADIATION INPUTS: SPECTRA-PKA staged (execution not performed; OpenMC activation: ${openmc})"
else
  echo "RADIATION INPUTS: NOT GENERATED. Pending: ${pending}."
  echo "  data: engine docs/external/spectra-pka-data.md (set PKA_DATA_DIRECTORY); spectrum: set NEUTRON_SPECTRUM_FILE"
fi
exit 0
