#!/usr/bin/env bash
# MOCK end-to-end campaign test (w-alloy-lux): runs every stage script in campaign order, cheaply, on CPU, to check that
# the stages' real outputs and inputs fit together (file names, schemas, exit codes). It tests PLUMBING, not science.
#
#   MATSIM_AGENTS_REPO=<engine checkout at the pin> MATSIM_PY=<python> MOCK_PSEUDO_DIR=<pslibrary UPF dir> \
#     campaigns/w-alloy-lux/mock/mock_campaign.sh [ROOT]
#
# Per stage, one of:
#   REAL     the real stage script runs, on the real HydraGNN model (CPU) or CPU tools, on a shrunk config copy
#   FIXTURE  the upstream outputs a stage needs from QE / OpenMC / GPU work are synthetic (mock_fixtures.py, every file
#            carries "MOCK"); the downstream stage is REAL
#   PLAN     the stage's default plan/dry-run mode (it cannot run without QE, a cluster, or finished data collection)
#   SKIP     needs finished round-0 data; reported, never counted as a pass
# The model gate is skipped with the integration-test override (nothing is qualified; ROOT must contain "integration-test").
# The production campaign is not touched: configs are copied to ROOT/campaign and shrunk there (mock_overlay.py).
set -uo pipefail
HERE="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SRC_CAMPAIGN="$(CDPATH= cd -P -- "${HERE}/.." && pwd -P)"
: "${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO}" "${MATSIM_PY:?set MATSIM_PY}" "${MOCK_PSEUDO_DIR:?set MOCK_PSEUDO_DIR (pslibrary UPF directory)}"
ROOT="${1:-${MOCK_ROOT_BASE:-${TMPDIR:-/tmp}}/integration-test-mock-$(date +%Y%m%d-%H%M%S)}"
case "${ROOT}" in *integration-test*) ;; *) echo "FAIL: ROOT must contain 'integration-test' (got ${ROOT})" >&2; exit 2 ;; esac
WORK="${ROOT}/campaign"; OUT="${ROOT}/out"; LOGS="${ROOT}/logs"
mkdir -p "${OUT}" "${LOGS}"; rm -rf "${WORK}"; cp -r "${SRC_CAMPAIGN}" "${WORK}"; rm -rf "${WORK}/mock"

# Lux module stack (HydraGNN deps); the module gcc's libstdc++ is needed on login nodes. Skipped where there is no Lux profile.
if [[ -f /sw/lux/init/profile ]]; then
  set +u; source /sw/lux/init/profile 2>/dev/null
  module load rocm/7.14.0 gcc/14.4.0 mpich/5.0.1 miniforge3/26.3.2-3 >/dev/null 2>&1
  export LD_LIBRARY_PATH="/sw/lux/gcc/14.4.0/lib64:${LD_LIBRARY_PATH:-}"; set -u
fi
# shellcheck disable=SC1091
source "${MATSIM_AGENTS_REPO}/deployments/common/hydragnn-env.sh" && hydragnn_export_pythonpath
export PYTHONPATH="${MATSIM_AGENTS_REPO}/src:${PYTHONPATH:-}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export MATSIM_AGENTS_REPO MATSIM_PY OUTPUT_DIR="${OUT}" MATSIM_PSEUDO_DIR="${MOCK_PSEUDO_DIR}"
# The campaign's starting model (inputs FT_INIT, MATSIM_FT_DATA): branch-7 has no bulk W minimum, so its defects are noise.
campaign_input() { "${MATSIM_PY}" -I -c 'import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))["inputs"][sys.argv[2]]["default"])' "${SRC_CAMPAIGN}/campaign.yaml" "$1"; }
export MATSIM_HYDRAGNN_LOGDIR="${MOCK_MODEL_LOGDIR:-$(campaign_input FT_INIT)}" MATSIM_HYDRAGNN_CHECKPOINT=ft_model.pk
export MATSIM_FT_DATA="${MATSIM_FT_DATA:-$(campaign_input MATSIM_FT_DATA)}"
[[ -f "${MATSIM_HYDRAGNN_LOGDIR}/ft_model.pk" ]] || { echo "FAIL: no ft_model.pk in ${MATSIM_HYDRAGNN_LOGDIR}" >&2; exit 2; }
export MATSIM_UNQUALIFIED_INTEGRATION_TEST=1
"${MATSIM_PY}" "${HERE}/mock_overlay.py" "${WORK}" "${OUT}" || exit 2

declare -a ROWS=(); BAD=0
stage_script() { awk -v id="$1" '$0 ~ "- id: "id"$"{f=1} f&&/script:/{print $2; exit}' "${WORK}/campaign.yaml" | sed 's#^campaigns/w-alloy-lux/#'"${WORK}"'/#'; }
fixture() { "${MATSIM_PY}" "${HERE}/mock_fixtures.py" "${OUT}" "$@" >> "${LOGS}/fixtures.log" 2>&1 || { echo "FIXTURE $* FAILED (see ${LOGS}/fixtures.log)"; BAD=$((BAD + 1)); }; }
# stage ID MODE "OK_CODES" [VAR=value ...]: run, record, compare with the accepted exit codes.
stage() {
  local id="$1" mode="$2" ok="$3"; shift 3
  local s rc t0; s="$(stage_script "${id}")"
  if [[ -n "${MOCK_STAGES:-}" && " ${MOCK_STAGES} " != *" ${id} "* ]]; then return; fi
  case "${id}" in defect_neb_mlip) rm -rf "${OUT}/neb-mlip" ;; kmc) rm -rf "${OUT}/kmc" ;; cluster_dynamics) rm -rf "${OUT}/cluster-dynamics" ;; material_classification) rm -rf "${OUT}/material-classification" ;; esac   # reruns
  if [[ "${mode}" == SKIP* ]]; then ROWS+=("$(printf '%-24s %-8s %-6s %s' "${id}" SKIP - "${mode#SKIP:}")"); return; fi
  t0=$SECONDS
  ( cd "${ROOT}" && env "$@" timeout "${STAGE_TIMEOUT:-1500}" bash "${s}" ) > "${LOGS}/${id}.log" 2>&1; rc=$?
  local verdict=PASS
  if [[ " ${ok} " != *" ${rc} "* ]]; then verdict=FAIL; BAD=$((BAD + 1)); fi
  # KNOWN-GAP: a defect this test found that needs a decision, not a patch; reported on every run until it is fixed.
  if [[ "${mode}" == KNOWN-GAP && ${rc} -eq 1 ]]; then verdict=GAP; BAD=$((BAD - 1)); fi
  ROWS+=("$(printf '%-24s %-8s rc=%-3s %-5s %4ss  %s' "${id}" "${mode}" "${rc}" "${verdict}" "$((SECONDS - t0))" "$(grep -v '^WARNING' "${LOGS}/${id}.log" | tail -1 | cut -c1-90)")")
}

# ---- campaign order ---------------------------------------------------------------------------------------------------
stage stage_pseudopotentials REAL   "0"
stage offline_checks         REAL   "0" "PYTHONPATH=${MATSIM_AGENTS_REPO}/src"   # the pinned HydraGNN tree has its own tests/ package
stage generate_inputs        REAL   "0"
stage radiation_inputs       REAL   "0"
stage pka_spectra            REAL   "0"
stage higher_level_dry_runs  REAL   "0"
stage defect_migration       PLAN   "0"
stage active_learning        REAL   "0"
stage finetune               "SKIP:needs finished round-0 labelled.extxyz (data collection in progress)" ""
stage mlip_qualification     PLAN   "0"
stage cascade_tde            PLAN   "0"
stage md_thermal_expansion   PLAN   "0"
stage ood_committee          "SKIP:needs committee members (fine-tuned variants)" ""
stage dft_validation         PLAN   "0"
fixture host alloy mlip                              # QE/GPU-free stand-ins for host_properties / alloy_sro_mc outputs + model config
stage host_properties        FIXTURE "0" "RUN=0"
stage alloy_sro_mc           FIXTURE "0" "RUN=0"
stage finite_temperature     REAL   "0"
stage alloy_elastic          REAL   "0 1" "RUN=1" "ALLOY_ELASTIC_SEEDS=0"   # rc 1 = not converged: the unqualified model gives a noisy stiffness
fixture cascades                                     # cascade ensemble records in the engine's shape (a real ensemble is keV-scale MD)
stage cascades               "SKIP:planning on the production 1,024-site cell takes >25 min on CPU (a smaller cell cannot place a Ta PKA in its central region); the fixture report feeds classification" ""
stage defect_catalog         REAL   "0" "RELAX=1"
stage defect_neb_mlip        REAL   "0" "DISPATCH=1"
stage kmc                    REAL   "0" "RUN=1"
stage kinetics_sources       "SKIP:needs per-bin yields from a real cascade ensemble (10+ cascades per spectrum bin); cluster_dynamics runs without sources" ""
stage cluster_dynamics       REAL   "0" "SOLVE=1"
stage material_classification REAL  "0" "RUN_MODE=dispatch"

echo; echo "MOCK CAMPAIGN ${ROOT}"; printf '%s\n' "${ROWS[@]}"
echo; echo "unexpected results: ${BAD}  (logs: ${LOGS}; outputs: ${OUT}; UNQUALIFIED-INTEGRATION-TEST marks the model gate as skipped)"
exit $(( BAD > 0 ))
