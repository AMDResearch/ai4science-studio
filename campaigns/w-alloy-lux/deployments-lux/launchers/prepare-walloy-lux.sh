#!/bin/bash
# Login-node preparation for the W-alloy campaign on Lux. Writes inputs only; submits nothing, runs no pw.x.
# usage: MATSIM_PY=<python with matsim_agents deps> MATSIM_PSEUDO_DIR=<pslibrary dir> \
#        prepare-walloy-lux.sh {kconv|full} OUT_DIR
#   kconv : 128-atom meshes k4/k6/k8 (equal k-spacing to 2x2x2/3x3x3/4x4x4 of the full cell; the configured full-cell mesh is 3x3x3 = k6).
#   full  : the 18 prepared calculations (15 SCF cells of 1,022-1,025 atoms, 3 NEB endpoint records) from prepare_campaign.
# Generation goes through the matsim-agents verb `matsim-agents dft prepare kconv|campaign` (matsim-agents PR "prepare verb and
# overlay"; in the pin since 966ea41b) on the engine's OWN campaign file (campaign.yaml engine.workflow_config, in the checkout at
# the pin) plus an allow-listed overlay of site values (`--set KEY=VALUE`), instead of a private copy of that file and a Python
# heredoc. The overlay is what the deployment copy campaign-lux.yaml carried: campaign_id, slurm.account (ACCOUNT, else the site
# default), slurm.qos/walltime/job_name (metadata only: this script never submits) and qe.conv_thr_ry. matsim-agents records every
# applied override in prepared_manifest.json and workload.json. Overrides (all optional, env first):
#   ACCOUNT                  slurm.account (else sites/lux.yaml scheduler.account.default when AI4S_PYTHON is set, else not set)
#   QOS (default normal)     slurm.qos            AI4S_PREP_JOB_NAME (default qe-1024-lux)   slurm.job_name
#   WALLTIME                 slurm.walltime (else the launch-plan row for the cell size, else 12:00:00)
#   AI4S_PREP_CAMPAIGN_ID    campaign_id (default: the engine file's campaign_id + "-<site>")
#   AI4S_QE_CONV_THR_RY      qe.conv_thr_ry, default 1.0e-9 (Max, 2026-12-06; the engine file says 1.0e-7). The ONE physics-kind
#                            override; it was carried by the deleted config copy.
#   AI4S_PREPARE_SET         extra overlay entries, space-separated KEY=VALUE (allow-listed by matsim-agents, e.g. "qe.ecutwfc_ry=160 qe.ecutrho_ry=1920"
#                            for a cutoff variant); an entry for a key above replaces that default
#   AI4S_ENGINE_WORKFLOW_CONFIG  the engine file (default: ${PROJECT_ROOT}/<campaign.yaml engine.workflow_config>)
# SCF-solver settings: the engine's NAMED SCF profile in AI4S_SCF_PROFILE (campaign.yaml engine.scf_profile, exported by
# tools/hpc/campaign_launch.sh) is passed to the engine (--scf-profile). The engine writes the values;
# this script never edits a generated input. Empty/unset = the engine default.
# FALLBACK: AI4S_PREPARE_LEGACY=1 uses the previous path (scripts/qe_kpoint_convergence.py prepare / prepare_campaign on the file
# CAMPAIGN (required; the deployment copy campaign-lux.yaml was deleted, git history has it); the overlay is not used.
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LUX_DIR="$(CDPATH= cd -P -- "${SCRIPT_DIR}/.." && pwd -P)"   # Studio: campaigns/w-alloy-lux/deployments-lux
PROJECT_ROOT="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout at the campaign pin)}}"
MODE="${1:?mode: kconv|full}"
OUT="${2:?output directory}"
# Lustre small-file latency made prepare_campaign not finish in 580 s (3.5 s on node-local /tmp), so generate under
# node-local /tmp and copy a tarball. Set PREP_LOCAL=0 to write straight into OUT. pw.in embeds MATSIM_PSEUDO_DIR:
# generate with the FINAL pseudo path (regenerate if it moves).
FINAL_OUT="${OUT}"
if [[ "${PREP_LOCAL:-1}" == "1" ]]; then
  WORK="$(mktemp -d "${TMPDIR:-/tmp}/walloy-prep.XXXXXX")"
  trap 'rm -rf "${WORK}"' EXIT
  OUT="${WORK}/out"
fi
PY="${MATSIM_PY:?set MATSIM_PY}"
: "${MATSIM_PSEUDO_DIR:?set MATSIM_PSEUDO_DIR (see setup/stage-pseudopotentials-lux.sh)}"
# The engine reads the UPFs from MATSIM_PSEUDO_DIR repeatedly; on Lustre that made generation take >10 min (1.9 s on
# /tmp, measured at engine b09096cf; the one-time copy of the 23 MB set from Lustre took 3.5 min on a loaded day). So generate against a node-local copy of the same files, then rewrite only the
# path string in the generated text files back to the final directory. No physics value is touched.
FINAL_PSEUDO="${MATSIM_PSEUDO_DIR}"
if [[ "${PREP_LOCAL:-1}" == "1" ]]; then
  cp -r "${FINAL_PSEUDO}" "${WORK}/pseudo"
  export MATSIM_PSEUDO_DIR="${WORK}/pseudo"
fi
# Bound BLAS/OpenMP threads: on a busy login node the default (all cores) oversubscribes badly.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
SCF_PROFILE="${AI4S_SCF_PROFILE:-}"
export SCF_PROFILE
STUDIO_CAMPAIGN="${LUX_DIR}/../campaign.yaml"
CAMPAIGN="${CAMPAIGN:-}"   # legacy path only (AI4S_PREPARE_LEGACY=1): the campaign file to prepare

engine_field() {  # engine_field KEY: a key of the campaign.yaml `engine:` block (plain text read; the validator owns the schema)
  awk '/^engine:/{f=1; next} /^[^ #]/{f=0} f' "${STUDIO_CAMPAIGN}" | sed -n "s/^  $1: *\([^ #]\+\).*/\1/p" | head -1
}
manifest_summary() {  # print one line per prepared calculation from prepared_manifest.json
  "${PY}" -I -c 'import json,sys
for e in json.load(open(sys.argv[1]))["calculations"]: print(e["calc_id"], e["kind"], e.get("atoms"), e["status"])' "$1"
}
refresh_sidecar_hashes() {
  # After the pseudo path rewrite the pw.in text differs from what matsim-agents hashed: re-hash it in prepared_manifest.json
  # (pw_in_sha256) and workload.json (input.sha256) so the recorded hashes describe the files actually handed over.
  "${PY}" -I - "$1" <<'PYEOF'
import hashlib, json, os, sys
root = sys.argv[1]
mpath = os.path.join(root, "prepared_manifest.json")
man = json.load(open(mpath))
for e in man["calculations"]:
    if not e.get("pw_in"):
        continue
    h = hashlib.sha256(open(os.path.join(root, e["pw_in"]), "rb").read()).hexdigest()
    e["pw_in_sha256"] = h
    w = e.get("workload_json")
    if w and os.path.exists(os.path.join(root, w)):
        wp = os.path.join(root, w); d = json.load(open(wp)); d.setdefault("input", {})["sha256"] = h
        json.dump(d, open(wp, "w"), indent=2); open(wp, "a").write("\n")
json.dump(man, open(mpath, "w"), indent=2, sort_keys=True); open(mpath, "a").write("\n")
PYEOF
}

if [[ "${AI4S_PREPARE_LEGACY:-0}" == "1" ]]; then
  echo "AI4S_PREPARE_LEGACY=1: previous generation path on ${CAMPAIGN} (no overlay, no manifest)" >&2
  [[ -f "${CAMPAIGN:-/nonexistent}" ]] || { echo "legacy path needs a campaign file: set CAMPAIGN=<file>. The deployment copy campaign-lux.yaml was deleted from this repo (find it with: git log --diff-filter=D --oneline -- "*campaign-lux.yaml"; restore with git show <that commit>^:<path>)" >&2; exit 2; }
  case "${MODE}" in
    kconv)
      PROFILE_ARGS=()
      [[ -z "${SCF_PROFILE}" ]] || PROFILE_ARGS=(--scf-profile "${SCF_PROFILE}")
      "${PY}" "${PROJECT_ROOT}/scripts/qe_kpoint_convergence.py" prepare --campaign "${CAMPAIGN}" --out "${OUT}" ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"}
      ;;
    full)
      REV="$(git -C "${PROJECT_ROOT}" rev-parse HEAD)"
      CAMPAIGN="${CAMPAIGN}" OUT="${OUT}" REV="${REV}" "${PY}" - <<'PYEOF'
import os
from pathlib import Path
from matsim_agents.workflows.full_supercell_campaign import FullSupercellCampaign, prepare_campaign
cfg = FullSupercellCampaign.from_yaml(os.environ["CAMPAIGN"]).with_scf_profile(os.environ.get("SCF_PROFILE") or None)
for e in prepare_campaign(cfg, Path(os.environ["OUT"]), git_revision=os.environ["REV"]):
    print(e["calc_id"], e["kind"], e["qe_atoms"], e["status"])
PYEOF
      ;;
    *) echo "mode must be kconv or full" >&2; exit 2 ;;
  esac
else
  WF_REL="$(engine_field workflow_config)"
  WORKFLOW_CONFIG="${AI4S_ENGINE_WORKFLOW_CONFIG:-${PROJECT_ROOT}/${WF_REL}}"
  [[ -f "${WORKFLOW_CONFIG}" ]] || { echo "engine campaign file not found: ${WORKFLOW_CONFIG} (campaign.yaml engine.workflow_config='${WF_REL}'; set AI4S_ENGINE_WORKFLOW_CONFIG)" >&2; exit 2; }
  SITE_NAME="$(sed -n 's/^site: *\([A-Za-z0-9_-]\+\).*/\1/p' "${STUDIO_CAMPAIGN}" | head -1)"
  BASE_ID="$(sed -n 's/^campaign_id: *\([A-Za-z0-9_.-]\+\).*/\1/p' "${WORKFLOW_CONFIG}" | head -1)"
  CAMPAIGN_ID="${AI4S_PREP_CAMPAIGN_ID:-${BASE_ID:+${BASE_ID}${SITE_NAME:+-${SITE_NAME}}}}"
  # shellcheck disable=SC1091
  source "${LUX_DIR}/setup/lux-launch-plan.sh"
  case "${MODE}" in kconv) lux_plan_load 128 ;; *) lux_plan_load "${CALC_N_ATOMS:-1024}" ;; esac
  ACCT="${ACCOUNT:-}"
  if [[ -z "${ACCT}" && -n "${AI4S_PYTHON:-}" ]]; then   # the site default (sites/lux.yaml), never a literal here
    ACCT="$(PYTHONPATH="${LUX_DIR}/../../../tools${PYTHONPATH:+:${PYTHONPATH}}" "${AI4S_PYTHON}" -W ignore -m ai4s_validate.campaign_render \
              "${STUDIO_CAMPAIGN}" get scheduler.account.default 2>/dev/null)" || ACCT=""
  fi
  SET_ARGS=()
  EXTRA_SET=" ${AI4S_PREPARE_SET:-} "
  add_set() { [[ -z "${2}" ]] || [[ "${EXTRA_SET}" == *" ${1}="* ]] || SET_ARGS+=(--set "${1}=${2}"); }
  add_set campaign_id "${CAMPAIGN_ID}"
  add_set slurm.account "${ACCT}"
  add_set slurm.qos "${QOS:-normal}"
  add_set slurm.walltime "${WALLTIME:-${PLAN_WALLTIME:-12:00:00}}"
  add_set slurm.job_name "${AI4S_PREP_JOB_NAME:-qe-1024-lux}"
  add_set qe.conv_thr_ry "${AI4S_QE_CONV_THR_RY:-1.0e-9}"
  for kv in ${AI4S_PREPARE_SET:-}; do SET_ARGS+=(--set "${kv}"); done
  PROFILE_ARGS=()
  [[ -z "${SCF_PROFILE}" ]] || PROFILE_ARGS=(--scf-profile "${SCF_PROFILE}")
  case "${MODE}" in
    kconv) VERB=kconv ;;
    full)  VERB=campaign ;;
    *) echo "mode must be kconv or full" >&2; exit 2 ;;
  esac
  # The engine installs a `matsim-agents` entry point (matsim_agents.cli:app) but has no __main__; call the app directly.
  "${PY}" -c 'from matsim_agents.cli import app; app()' dft prepare "${VERB}" --workflow-config "${WORKFLOW_CONFIG}" --output-dir "${OUT}" \
    ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} ${SET_ARGS[@]+"${SET_ARGS[@]}"} > /dev/null \
    || { echo "matsim-agents dft prepare ${VERB} failed (an engine pin without the verb? use AI4S_PREPARE_LEGACY=1)" >&2; exit 1; }
  [[ -f "${OUT}/prepared_manifest.json" ]] || { echo "matsim-agents wrote no prepared_manifest.json in ${OUT}" >&2; exit 1; }
  manifest_summary "${OUT}/prepared_manifest.json"
fi
if [[ "${PREP_LOCAL:-1}" == "1" ]]; then
  grep -rlF "${WORK}/pseudo" "${OUT}" | xargs -r sed -i "s|${WORK}/pseudo|${FINAL_PSEUDO}|g"
  # prepared_manifest.json / workload.json (verb path): their paths are relative to OUT and survive; only the recorded pw.in hash is stale.
  [[ "${AI4S_PREPARE_LEGACY:-0}" == "1" ]] || refresh_sidecar_hashes "${OUT}"
  # campaign_manifest.json still records the node-local generation directory (a provenance string, not an input path).
  if grep -rqF "${WORK}/pseudo" "${OUT}"; then echo "warning: node-local pseudo path still present" >&2; fi
  mkdir -p "$(dirname "${FINAL_OUT}")"
  tar -C "$(dirname "${OUT}")" -czf "${FINAL_OUT}.tgz" "$(basename "${OUT}")"
  echo "wrote ${FINAL_OUT}.tgz (extract with: mkdir -p DIR && tar -xzf ${FINAL_OUT}.tgz -C DIR --strip-components=1)"
fi
echo "prepared ${MODE}; nothing submitted"
