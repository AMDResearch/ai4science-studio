#!/usr/bin/env bash
# Sourced by stage scripts. Inputs come from the environment that tools/hpc/campaign_launch.sh prepares.
# Required: MATSIM_AGENTS_REPO (engine checkout at the campaign pin), MATSIM_PY (python with matsim_agents deps).
# Optional: OUTPUT_DIR (default ./walloy-run-<date>), MATSIM_PSEUDO_DIR.
: "${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO}"
: "${MATSIM_PY:?set MATSIM_PY (python with matsim_agents deps, e.g. an environment built from the engine at the pin)}"
export PROJECT_ROOT="${MATSIM_AGENTS_REPO}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export XALT_EXECUTABLE_TRACKING=no
OUTPUT_DIR="${OUTPUT_DIR:-$PWD/walloy-run-$(date +%Y%m%d)}"
# Resolve against the caller's directory now: the `cd` into the engine checkout below would
# otherwise put a relative --output-dir (e.g. runs/demo) inside the engine repository.
[[ "${OUTPUT_DIR}" = /* ]] || OUTPUT_DIR="${PWD}/${OUTPUT_DIR}"
STAGE_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LUX_DIR="$(CDPATH= cd -P -- "${STAGE_DIR}/../deployments-lux" && pwd -P)"
export LUX_DIR OUTPUT_DIR
cd "${PROJECT_ROOT}" || exit 2
# The engine installs a `matsim-agents` entry point (matsim_agents.cli:app) but has no __main__; call the app directly.
matsim_agents() { "${MATSIM_PY}" -c 'from matsim_agents.cli import app; app()' "$@"; }

# require_engine_pin: refuse to work unless the engine checkout is at engine.commit (campaign.yaml), or a descendant (warns).
# Exit 7: not at the pin / unrelated history. Override (loudly): ENGINE_PIN_CHECK=skip. Expected sha: ENGINE_COMMIT or campaign.yaml.
require_engine_pin() {
  local want have
  want="${ENGINE_COMMIT:-$(sed -n 's/^  commit: *\([0-9a-f]\{40\}\).*/\1/p' "${STAGE_DIR}/../campaign.yaml" | head -1)}"
  if [[ "${ENGINE_PIN_CHECK:-}" == skip ]]; then echo "WARNING: engine pin check SKIPPED (ENGINE_PIN_CHECK=skip); results are not reproducible at ${want:-?}" >&2; return 0; fi
  [[ ${#want} -eq 40 ]] || { echo "FAIL: cannot determine engine.commit (set ENGINE_COMMIT)" >&2; exit 7; }
  have="$(git -C "${MATSIM_AGENTS_REPO}" rev-parse HEAD 2>/dev/null)" || { echo "FAIL: ${MATSIM_AGENTS_REPO} is not a git checkout" >&2; exit 7; }
  if [[ "${have}" == "${want}" ]]; then
    :
  elif git -C "${MATSIM_AGENTS_REPO}" merge-base --is-ancestor "${want}" "${have}" 2>/dev/null; then
    echo "WARNING: engine checkout ${have:0:8} is a DESCENDANT of the pin ${want:0:8}; not the pinned commit" >&2
  else
    echo "FAIL: engine checkout ${have:0:8} is not the pin ${want:0:8} nor a descendant" >&2; exit 7
  fi
  if [[ -n "$(git -C "${MATSIM_AGENTS_REPO}" status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
    echo "WARNING: engine checkout has uncommitted changes to tracked files" >&2
  fi
  # MATSIM_PY must import matsim_agents from this checkout (PYTHONPATH puts it first), not another install.
  local loc
  loc="$("${MATSIM_PY}" -c 'import matsim_agents,os;print(os.path.realpath(matsim_agents.__file__))' 2>/dev/null)" || { echo "FAIL: MATSIM_PY cannot import matsim_agents" >&2; exit 7; }
  case "${loc}" in "$(realpath "${MATSIM_AGENTS_REPO}")"/*) ;; *) echo "FAIL: MATSIM_PY imports matsim_agents from ${loc}, not ${MATSIM_AGENTS_REPO}" >&2; exit 7 ;; esac
}

# require_qualified_model: in run/dispatch mode (RUN=1 or DISPATCH=1) refuse to use the model unless the
# record written by mlip_qualification.sh (engine mlip_qualify.py) passed for exactly these model files.
# No skip switch: requalify after any change to the checkpoint. Plan mode (default) does not call the model.
# Exit 8: record missing, failed, or made for another model.
require_qualified_model() {
  [[ "${RUN:-0}" == 1 || "${DISPATCH:-0}" == 1 ]] || return 0
  local dest="${OUTPUT_DIR}/mlip-qualification" q=scripts/diagnostics/mlip_qualify.py
  [[ -f "${q}" ]] || { echo "FAIL: engine checkout has no ${q}; the pin must include the model gate" >&2; exit 8; }
  [[ -f "${dest}/mlip-eval.yaml" && -f "${dest}/model-qualification.json" ]] \
    || { echo "FAIL: no model record in ${dest}; run mlip_qualification with RUN=1 MATSIM_HYDRAGNN_GATE=1 first" >&2; exit 8; }
  "${MATSIM_PY}" "${q}" verify --mlip-config "${dest}/mlip-eval.yaml" --record "${dest}/model-qualification.json" \
    || { echo "FAIL: model not qualified (see above)" >&2; exit 8; }
}
