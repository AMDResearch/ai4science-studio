#!/usr/bin/env bash
# Stage radiation_inputs (guide step 7): compute the neutron spectrum with OpenMC, then stage SPECTRA-PKA inputs.
# Login node, CPU only (OpenMC transport ~15 s). Never builds or downloads anything and never runs SPECTRA-PKA itself (stage pka_spectra does).
#
#   1. SPECTRA-PKA tool check (engine `external spectra-pka check`).
#   2. Neutron spectrum: NEUTRON_SPECTRUM_FILE if you supply one, else the 3D EU-DEMO sector spectrum of stage
#      demo_sector_transport (the campaign default, UNVALIDATED). The 1D slab (`external openmc spectrum`, model:
#      config/radiation-transport-lux.yaml) runs only with RADIATION_SPECTRUM_MODEL=slab.
#   3. SPECTRA-PKA campaign generated from the alloy composition, the TENDL matrices and that spectrum; `prepare`.
# Exit 0: tool usable and either inputs staged or the pending pieces listed (read the "RADIATION INPUTS:" line).
# Exit 5: SPECTRA-PKA tool unusable.  Exit 1: the OpenMC transport run or `spectra-pka prepare` failed.
# Exit 3: no 3D sector spectrum (run demo_sector_transport first) and RADIATION_SPECTRUM_MODEL is not slab.
# Env: SPECTRA_PKA_EXECUTABLE_PATH, PKA_DATA_DIRECTORY (TENDL matrices; fetch-data), OPENMC_ROOT
#   (default: engine .hpc-build/lux/openmc), NEUTRON_SPECTRUM_FILE (optional override), RADIATION_TRANSPORT_CONFIG,
#   RADIATION_SPECTRUM_MODEL (sector, the default, or slab).
# PKA_SPECTRUM_FILE (optional): you supply the PKA spectrum itself; this stage then does nothing (see pka_spectra.sh).
set -uo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
mkdir -p "${OUTPUT_DIR}/logs"
LOGS="${OUTPUT_DIR}/logs"; RAD="${OUTPUT_DIR}/radiation"; mkdir -p "${RAD}"
if [ -n "${PKA_SPECTRUM_FILE:-}" ]; then
  echo "RADIATION INPUTS: SKIPPED (PKA_SPECTRUM_FILE is set; stage pka_spectra imports it, no SPECTRA-PKA or OpenMC needed)"
  exit 0
fi
RADIATION_ARTIFACTS="${WALLOY_RADIATION_ARTIFACTS:-${PROJECT_ROOT}/../walloy-run-pka/radiation}"
# The archived artifacts are for the campaign alloy; a hypothesis branch computes its own.
if [[ -z "${ALLOY_COMPOSITION_JSON:-}" && -s "${RADIATION_ARTIFACTS}/demo-sector/neutron-spectrum.json" \
   && -s "${RADIATION_ARTIFACTS}/pka-spectrum.json" \
   && -s "${RADIATION_ARTIFACTS}/pka-spectrum-reaction.json" \
   && -s "${RADIATION_ARTIFACTS}/pka-spectrum-cascade.json" ]]; then
  mkdir -p "${RAD}/demo-sector/geometry"
  for name in pka-spectrum.json pka-spectrum.json.notes.json pka-spectrum-reaction.json \
              pka-spectrum-cascade.json pka-spectrum-full.json spectra-pka-campaign.yaml; do
    [[ ! -s "${RADIATION_ARTIFACTS}/${name}" ]] || cp -n "${RADIATION_ARTIFACTS}/${name}" "${RAD}/"
  done
  for name in neutron-spectrum.json geometry/dagmc.h5m geometry/geometry.json; do
    [[ ! -s "${RADIATION_ARTIFACTS}/demo-sector/${name}" ]] || \
      cp -n "${RADIATION_ARTIFACTS}/demo-sector/${name}" "${RAD}/demo-sector/${name}"
  done
  RADIATION_ARTIFACTS="${RADIATION_ARTIFACTS}" RAD="${RAD}" "${MATSIM_PY}" - <<'PY'
import hashlib, json, os, pathlib
source, dest = pathlib.Path(os.environ["RADIATION_ARTIFACTS"]), pathlib.Path(os.environ["RAD"])
names = ("demo-sector/neutron-spectrum.json", "pka-spectrum.json", "pka-spectrum-reaction.json", "pka-spectrum-cascade.json")
files = {}
for name in names:
    src, out = source / name, dest / name
    json.loads(src.read_text())
    if not out.is_file():
        raise SystemExit(f"radiation import failed: {out} is missing")
    files[name] = {"sha256": hashlib.sha256(src.read_bytes()).hexdigest()}
    if hashlib.sha256(out.read_bytes()).hexdigest() != files[name]["sha256"]:
        raise SystemExit(f"radiation import mismatch for {name}; use a fresh OUTPUT_DIR")
(dest / "imported-artifacts.json").write_text(json.dumps(
    {"source": str(source.resolve()), "status": "EXPLORATORY_UNVALIDATED", "files": files},
    indent=2, sort_keys=True) + "\n")
print(f"RADIATION INPUTS: imported completed 3D transport and PKA artifacts from {source}")
PY
  exit $?
fi
export SPECTRA_PKA_EXECUTABLE_PATH="${SPECTRA_PKA_EXECUTABLE_PATH:-${HPC_BUILD_ROOT}/lux/SPECTRA-PKA/spectra-pka}"
export PKA_DATA_DIRECTORY="${PKA_DATA_DIRECTORY:-${PROJECT_ROOT}/../spectra-pka-data/TENDL2023n-pka}"
OPENMC_ROOT="${OPENMC_ROOT:-${HPC_BUILD_ROOT}/lux/openmc}"
TRANSPORT_CFG="${RADIATION_TRANSPORT_CONFIG:-${STAGE_DIR}/../config/radiation-transport-lux.yaml}"
EXAMPLE="examples/external/spectra-pka/campaign.yaml"

if [ ! -x "${SPECTRA_PKA_EXECUTABLE_PATH}" ]; then
  echo "FAIL: SPECTRA-PKA executable not found: ${SPECTRA_PKA_EXECUTABLE_PATH}"
  echo "      build it: bash deployments/lux/setup/build-spectra-pka-lux.sh (engine checkout)"
  exit 5
fi
if ! matsim_agents external spectra-pka check -c "${EXAMPLE}" > "${LOGS}/spectra-pka-check.json" 2> "${LOGS}/spectra-pka-check.err"; then
  echo "FAIL: 'external spectra-pka check' errored (see ${LOGS}/spectra-pka-check.err):"; tail -3 "${LOGS}/spectra-pka-check.err"
  echo "      the engine extra 'spectra-pka' (mendeleev) must be installed in MATSIM_PY"; exit 5
fi
echo "SPECTRA-PKA: executable usable"

# --- neutron spectrum ---
SPECTRUM="${NEUTRON_SPECTRUM_FILE:-}"
SECTOR_SPECTRUM="${RAD}/demo-sector/neutron-spectrum.json"
if [ -n "${SPECTRUM}" ]; then
  echo "Neutron spectrum: supplied (${SPECTRUM}); OpenMC transport skipped"
elif [ -f "${SECTOR_SPECTRUM}" ] && [ "${RADIATION_SPECTRUM_MODEL:-sector}" != slab ]; then
  SPECTRUM="${SECTOR_SPECTRUM}"
  echo "Neutron spectrum: 3D DEMO sector from stage demo_sector_transport (UNVALIDATED); 1D slab skipped"
elif [ "${RADIATION_SPECTRUM_MODEL:-sector}" != slab ]; then
  echo "FAIL: 3D sector spectrum not found: ${SECTOR_SPECTRUM}"
  echo "      run stage demo_sector_transport first (or set RADIATION_SPECTRUM_MODEL=slab for the 1D slab)"; exit 3
elif [ -f "${OPENMC_ROOT}/activate.sh" ] && [ -x "${OPENMC_ROOT}/src/build/bin/openmc" ]; then
  SPECTRUM="${RAD}/openmc-spectrum/neutron-spectrum.json"
  if [ -f "${SPECTRUM}" ]; then
    echo "Neutron spectrum: reusing ${SPECTRUM}"
  else
    rm -rf "${RAD}/openmc-spectrum"
    SITE="$("${MATSIM_PY}" -c 'import site; print(site.getsitepackages()[0])')"
    # openmc lives in its own venv; borrow the engine packages from MATSIM_PY's site-packages.
    ( source "${OPENMC_ROOT}/activate.sh"
      export OPENMC_EXECUTABLE="${OPENMC_ROOT}/src/build/bin/openmc" PYTHONPATH="${PROJECT_ROOT}/src:${SITE}"
      python -c 'from matsim_agents.cli import app; app()' external openmc spectrum \
        -c "${TRANSPORT_CFG}" --output-dir "${RAD}/openmc-spectrum" --execute ) > "${LOGS}/openmc-spectrum.log" 2>&1 \
      || { echo "FAIL: OpenMC transport failed (see ${LOGS}/openmc-spectrum.log):"; tail -5 "${LOGS}/openmc-spectrum.log"; exit 1; }
    echo "Neutron spectrum: computed by OpenMC -> ${SPECTRUM} (UNVALIDATED D-T first-wall layered model, see campaigns/w-alloy-lux/docs/radiation-transport-model.md)"
  fi
else
  SPECTRUM=""
  echo "Neutron spectrum: OpenMC NOT AVAILABLE under ${OPENMC_ROOT} (engine deployments/lux/setup/build-openmc-lux.sh)"
fi

# --- SPECTRA-PKA campaign + prepare ---
pending=""
[ -n "${SPECTRUM}" ] || pending="${pending} neutron_spectrum"
ls "${PKA_DATA_DIRECTORY}"/*s.asc >/dev/null 2>&1 || pending="${pending} nuclear_data(PKA_DATA_DIRECTORY=${PKA_DATA_DIRECTORY})"
if [ -n "${pending}" ]; then
  echo "RADIATION INPUTS: NOT GENERATED. Pending:${pending}"
  echo "  data: matsim-agents external spectra-pka fetch-data (docs/external/spectra-pka-data.md)"
  exit 0
fi
CFG="${RAD}/spectra-pka-campaign.yaml"
"${MATSIM_PY}" - "${EXAMPLE}" "${CFG}" "${SPECTRUM}" "${PKA_DATA_DIRECTORY}" "${SPECTRA_PKA_EXECUTABLE_PATH}" "${RAD}" <<'PY'
import json, os, sys, yaml
ex, out, spec, data, exe, rad = sys.argv[1:]
d = yaml.safe_load(open(ex))
t = d["external_tools"]["spectra_pka"]
t.update(executable=exe, nuclear_data_root=data, workdir=f"{rad}/spectra-pka")
n = {"W": 640, "Ta": 128, "Cr": 64, "V": 96, "Hf": 32, "Mo": 64}   # 1,024-site cell (engine examples/fusion_bcc_1024/application.yaml)
# A campaign cycle passes the hypothesis composition here, so the PKA spectrum follows the composition.
if os.environ.get("ALLOY_COMPOSITION_JSON"):
    n = {k: float(v) for k, v in json.loads(os.environ["ALLOY_COMPOSITION_JSON"]).items()}
tot = sum(n.values())
c = d["campaign"]
alloy_id = os.environ.get("ALLOY_ID", "W640Ta128Cr64V96Hf32Mo64")
c.update(scenario_id=f"w-ta-cr-v-hf-mo-{alloy_id.lower()}", parent_alloy_id=alloy_id,
         composition={k: v / tot for k, v in n.items()}, results_stub="w_alloy_lux",
         nuclear_data_identity="TENDL-2023 neutron PKA matrices (TENDL2023n), 294 K")
c["isotope_overrides"] = {"Ta": {181: 1.0}}   # same isotopics as the OpenMC model (only Ta-181 has a TENDL matrix)
c["flux"].pop("file", None)
c["flux"].update(spectrum_file=spec, identity= "OpenMC D-T first-wall layered-slab spectrum (unvalidated; see docs/radiation-transport-model.md)" if "openmc-spectrum" in spec else ("OpenMC 3D generic EU-DEMO HCPB sector spectrum (unvalidated; engine docs/external/fusion-neutronics-model.md)" if "demo-sector" in spec else "supplied spectrum"))
yaml.safe_dump(d, open(out, "w"), sort_keys=False)
PY
matsim_agents external spectra-pka check -c "${CFG}" > "${LOGS}/spectra-pka-check-final.json" 2> "${LOGS}/spectra-pka-check-final.err"
status="$("${MATSIM_PY}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "${LOGS}/spectra-pka-check-final.json" 2>/dev/null || echo unknown)"
echo "SPECTRA-PKA engine status: ${status}"
if [ "${status}" = "READY" ]; then
  if ! matsim_agents external spectra-pka prepare -c "${CFG}" > "${LOGS}/spectra-pka-prepare.log" 2>&1; then
    echo "RADIATION INPUTS: NOT GENERATED. 'spectra-pka prepare' failed:"; head -4 "${LOGS}/spectra-pka-prepare.log"
    echo "  (full log: ${LOGS}/spectra-pka-prepare.log)"; exit 1
  fi
  echo "RADIATION INPUTS: STAGED in ${RAD}/spectra-pka (run stage pka_spectra to execute SPECTRA-PKA; spectrum from ${SPECTRUM})"
else
  echo "RADIATION INPUTS: NOT GENERATED. Engine status ${status}; see ${LOGS}/spectra-pka-check-final.{json,err}"
fi
exit 0
