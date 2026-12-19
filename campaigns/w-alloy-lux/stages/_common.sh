#!/usr/bin/env bash
# Sourced by stage scripts. Inputs come from the environment that tools/hpc/campaign_launch.sh prepares.
# Required: MATSIM_AGENTS_REPO (engine checkout at the campaign pin) and ONE python source:
#   MATSIM_PY               a python with matsim_agents deps (e.g. a venv built from the engine at the pin), or
#   MATSIM_CONTAINER=1      run python inside the ROCm PyTorch SIF (has torch): needs MATSIM_SIF; optional
#                           MATSIM_CONTAINER_OVERLAY (ext3 .img, mounted :ro), MATSIM_CONTAINER_PYPATH (dir inside the
#                           image/overlay with the pip-installed matsim_agents deps, default /opt/matsim-pkgs) and
#                           MATSIM_CONTAINER_ROCM=1 (adds --rocm; GPU nodes only), MATSIM_CONTAINER_ENV (comma-separated KEY=VAL
#                           passed with --env, e.g. MPI4PY_LIBMPI=... for the HydraGNN overlay). Build recipe: recipes/w-alloy-lux/torch-container.md.
# Optional: OUTPUT_DIR (default ./walloy-run-<date>), MATSIM_PSEUDO_DIR.
: "${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO}"
if [[ "${MATSIM_CONTAINER:-0}" == "1" ]]; then
  : "${MATSIM_SIF:?MATSIM_CONTAINER=1 needs MATSIM_SIF (ROCm PyTorch SIF)}"
  _wrap="$(mktemp "${TMPDIR:-/tmp}/matsim-py.XXXXXX")"
  {
    echo '#!/usr/bin/env bash'
    echo 'exec apptainer exec ${MATSIM_CONTAINER_ROCM:+--rocm} \'
    echo '  ${MATSIM_CONTAINER_OVERLAY:+--overlay "${MATSIM_CONTAINER_OVERLAY}:ro"} \'
    echo '  --bind "${MATSIM_AGENTS_REPO}:${MATSIM_AGENTS_REPO}" --bind "${OUTPUT_DIR}:${OUTPUT_DIR}" \'
    echo '  ${MATSIM_PSEUDO_DIR:+--bind "${MATSIM_PSEUDO_DIR}:${MATSIM_PSEUDO_DIR}"} \'
    echo '  ${MATSIM_CONTAINER_ENV:+--env "${MATSIM_CONTAINER_ENV}"} \'
    echo '  --env "PYTHONPATH=${MATSIM_AGENTS_REPO}/src:${MATSIM_CONTAINER_PYPATH:-/opt/matsim-pkgs}" \'
    echo '  "${MATSIM_SIF}" python3 "$@"'
  } > "${_wrap}"
  chmod +x "${_wrap}"
  export MATSIM_PY="${_wrap}"
  export MATSIM_AGENTS_REPO MATSIM_SIF MATSIM_CONTAINER_OVERLAY MATSIM_CONTAINER_PYPATH MATSIM_CONTAINER_ROCM MATSIM_CONTAINER_ENV MATSIM_PSEUDO_DIR
fi
: "${MATSIM_PY:?set MATSIM_PY (python with matsim_agents deps, e.g. an environment built from the engine at the pin) or MATSIM_CONTAINER=1}"
export PROJECT_ROOT="${MATSIM_AGENTS_REPO}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export XALT_EXECUTABLE_TRACKING=no
# Bound BLAS/OpenMP threads: the default (all cores) oversubscribes a busy login node.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-$PWD/walloy-run-$(date +%Y%m%d)}"
# Resolve against the caller's directory now: the `cd` into the engine checkout below would
# otherwise put a relative --output-dir (e.g. runs/demo) inside the engine repository.
[[ "${OUTPUT_DIR}" = /* ]] || OUTPUT_DIR="${PWD}/${OUTPUT_DIR}"
STAGE_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# The branch alloy config: the campaign alloy config with the hypothesis composition of this branch, if any.
ALLOY_CONFIG="${STAGE_DIR}/../config/alloy-sro-six-element-lux.yaml"
if [[ -n "${ALLOY_COMPOSITION_JSON:-}" ]]; then
  mkdir -p "${OUTPUT_DIR:-.}/alloy-config"
  _branch_alloy="${OUTPUT_DIR:-.}/alloy-config/alloy-sro-six-element.yaml"
  # The branch's QE parent cell is the ENGINE's campaign file (campaign.yaml engine.workflow_config, in the checkout at the pin) with the
  # branch composition: the deployment copy config/campaign-lux.yaml is deleted. prepare-walloy-lux.sh reads the result through
  # AI4S_ENGINE_WORKFLOW_CONFIG (exported below), so `matsim-agents dft prepare campaign` generates the branch parent.
  _engine_wf="$(sed -n 's/^  workflow_config: *\([^ #]\+\).*/\1/p' "${STAGE_DIR}/../campaign.yaml" | head -1)"
  _engine_wf="${AI4S_ENGINE_WORKFLOW_CONFIG:-${MATSIM_AGENTS_REPO}/${_engine_wf:-examples/fusion_bcc_1024/campaign.yaml}}"
  "${MATSIM_PY:-python3}" -I - "${ALLOY_CONFIG}" "${_branch_alloy}" "${_engine_wf}" <<'PY' || exit 2
import json, os, sys, uuid, yaml
base, out, engine_wf = sys.argv[1:]


def publish(path, dump):
  # Concurrent jobs of a branch rewrite these files; rename keeps every reader on a complete copy.
  tmp = f"{path}.{uuid.uuid4().hex}.tmp"  # PIDs repeat across nodes
  with open(tmp, "w") as handle:
    dump(handle)
  os.replace(tmp, path)


c = yaml.safe_load(open(base))
comp = json.loads(os.environ["ALLOY_COMPOSITION_JSON"])
original_species = list(c["species"])
selected = [element for element in original_species if float(comp.get(element, 0)) > 0]
if set(comp) - set(original_species) or not selected:
  sys.exit("unsupported or empty branch composition")
c["species"] = selected
sites = 2 * c["mc_supercell"][0] ** 3
# Snap to integer site counts on the MC supercell so every stage builds the same cell.
raw = [float(comp.get(s, 0)) * sites for s in c["species"]]
n = [int(x) for x in raw]
for i in sorted(range(len(raw)), key=lambda i: -(raw[i] - n[i]))[: sites - sum(n)]:
    n[i] += 1
present = [(element, count) for element, count in zip(c["species"], n) if count > 0]
c["species"] = [element for element, count in present]
c["mc_composition"] = [count / sites for element, count in present]
projected = []
for composition in c["training_compositions"]:
  values = dict(zip(original_species, composition))
  weights = [values[element] for element in c["species"]]
  total = sum(weights)
  if total > 0:
    normalized = [value / total for value in weights]
    if normalized not in projected:
      projected.append(normalized)
c["training_compositions"] = [list(c["mc_composition"])] + [
  values for values in projected if values != c["mc_composition"]
]
publish(out, lambda h: yaml.safe_dump(c, h, sort_keys=False))
frac = dict(zip(c["species"], c["mc_composition"]))
config = os.path.dirname(base)
t = yaml.safe_load(open(os.path.join(config, "radiation-transport-lux.yaml")))
for layer in t["model"]["layers"]:
    if layer["name"] == t["model"]["tally_layer"]:
        layer["components"][0]["composition"] = frac
        density = layer["components"][0]["density_g_cm3"]
publish(os.path.join(os.path.dirname(out), "radiation-transport.yaml"), lambda h: yaml.safe_dump(t, h, sort_keys=False))
publish(os.path.join(os.path.dirname(out), "armour.json"), lambda h: json.dump({"composition": frac, "density_g_cm3": density}, h))
q = yaml.safe_load(open(engine_wf))
parent = 2 * q["parent_supercell"]["conventional_repeats"][0] ** 3
raw = [frac[s] * parent for s in c["species"]]
m = [int(x) for x in raw]
for i in sorted(range(len(raw)), key=lambda i: -(raw[i] - m[i]))[: parent - sum(m)]:
    m[i] += 1
q["parent_supercell"]["composition"] = dict(zip(c["species"], m))
if q.get("magnetism"):
  magnetic_elements = {element: settings for element, settings in q["magnetism"]["elements"].items()
             if q["parent_supercell"]["composition"].get(element, 0) > 0}
  if magnetic_elements:
    q["magnetism"]["elements"] = magnetic_elements
  else:
    q["magnetism"] = None
publish(os.path.join(os.path.dirname(out), "campaign-lux.yaml"), lambda h: yaml.safe_dump(q, h, sort_keys=False))
PY
  ALLOY_CONFIG="${_branch_alloy}"
  # Both the slab and the 3D DEMO sector (demo_sector_transport) use the branch alloy as armour.
  export RADIATION_TRANSPORT_CONFIG="${RADIATION_TRANSPORT_CONFIG:-${OUTPUT_DIR:-.}/alloy-config/radiation-transport.yaml}"
  export ARMOUR_JSON="${OUTPUT_DIR:-.}/alloy-config/armour.json"
  export AI4S_ENGINE_WORKFLOW_CONFIG="${OUTPUT_DIR:-.}/alloy-config/campaign-lux.yaml"
fi
export ALLOY_CONFIG
LUX_DIR="$(CDPATH= cd -P -- "${STAGE_DIR}/../deployments-lux" && pwd -P)"
export LUX_DIR OUTPUT_DIR
if [[ -z "${MATSIM_HYDRAGNN_LOGDIR:-}" && -n "${FT_INIT:-}" ]]; then
  export MATSIM_HYDRAGNN_LOGDIR="${FT_INIT}"
  export MATSIM_HYDRAGNN_CHECKPOINT=ft_model.pk
fi
if [[ -z "${ALLOW_UNQUALIFIED_MLIP:-}" && "$("${MATSIM_PY}" -I -c 'import sys,yaml; d=yaml.safe_load(open(sys.argv[1])) or {}; print(int(bool((d.get("execution_policy") or {}).get("allow_unqualified_mlip",False))))' "${STAGE_DIR}/../campaign.yaml")" == 1 ]]; then
  export ALLOW_UNQUALIFIED_MLIP=1
fi
# The campaign's one MLIP model: mlip_qualification writes ${OUTPUT_DIR}/current-model.env when a model passes, and it wins over
# any exported MATSIM_HYDRAGNN_* so every stage runs the qualified model. Only mlip_qualification (a candidate) opts out.
CURRENT_MODEL_ENV="${OUTPUT_DIR}/current-model.env"
CAMPAIGN_MODEL_ENV="${CAMPAIGN_ROOT:-}/models/current-model.env"
# A branch runs its own qualified model; before it has one, the campaign's promoted model.
if [[ ! -f "${CURRENT_MODEL_ENV}" && -n "${CAMPAIGN_ROOT:-}" && -f "${CAMPAIGN_MODEL_ENV}" && "${MATSIM_QUALIFYING_CANDIDATE:-0}" != 1 ]]; then
  CURRENT_MODEL_ENV="${CAMPAIGN_MODEL_ENV}"
fi
if [[ -f "${CURRENT_MODEL_ENV}" && "${MATSIM_QUALIFYING_CANDIDATE:-0}" != 1 ]]; then
  _prev_logdir="${MATSIM_HYDRAGNN_LOGDIR:-}"
  unset MATSIM_HYDRAGNN_NEWHEAD MATSIM_HYDRAGNN_MAX_NEIGHBOURS MATSIM_FT_DATA MATSIM_MLIP_MAGNETIC_MOMENTS
  # shellcheck disable=SC1090
  source "${CURRENT_MODEL_ENV}"
  [[ -z "${_prev_logdir}" || "${_prev_logdir}" == "${MATSIM_HYDRAGNN_LOGDIR}" ]] \
    || echo "NOTE: MATSIM_HYDRAGNN_LOGDIR=${_prev_logdir} ignored; using the qualified model of ${CURRENT_MODEL_ENV}" >&2
fi
cd "${PROJECT_ROOT}" || exit 2
# The engine installs a `matsim-agents` entry point (matsim_agents.cli:app) but has no __main__; call the app directly.
# HPC builds (OpenMC, CAD/DAGMC, SPECTRA-PKA) are not in git: a pinned engine worktree has none of them,
# so they come from the shared engine checkout unless HPC_BUILD_ROOT says otherwise.
export HPC_BUILD_ROOT="${HPC_BUILD_ROOT:-$(cd "${STAGE_DIR}/../../../.." && pwd)/matsim-agents/.hpc-build}"

matsim_agents() { "${MATSIM_PY}" -c 'from matsim_agents.cli import app; app()' "$@"; }

# require_start_model DIR: a fine-tune initializer named in STARTING_MODEL_SHA256 must match its recorded checksum,
# so an archived starting model cannot be swapped or edited unnoticed. Other initializers (branch-7) pass with a note.
STARTING_MODEL_SHA256=(
  "/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/hydragnn-finetune-WTaCrVHfMo-k666-e180/training/full-train-20261218-clean-e300/f-sd3-pm-s1/model:f71f6af998e5012663e98fe93e8d19661c78dc108541bc7b0baaaca60df6ea79"
  "/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/hydragnn-finetune-WTaCrVHfMo-k666-e180/training/ft2-20261216/model-mh:efb111a2fb668d3ebdc12ad3b5ef4e1390ca480702c27f996ded0d5d2ba23c8e"
  "/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/hydragnn-finetune-WTaCrVHfMo-k666-e180/training/ft2-20261216/model-ctrl:28d70bd82c932e70c56700ff551fdaa8e31b33af043d63982c14830aa2d9e017"
  "/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/hydragnn-finetune-WTaCrVHfMo-k666-e180/training/ft1-models-20261208/lr3e-5-terms__mh/model:e9a197e5f6f76f01b44d3d382e4f5089d4fd1cb3060543b0d2cc4eaaa1c45cc9"
  "/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/hydragnn-finetune-WTaCrVHfMo-k666-e180/training/ft1-models-20261208/lr3e-5-terms-ctrl__ctrl/model:6cfdf55dc982ffe4a8382c3cdeca6e090f8285d0d37aff8217b36fe581fedac0"
)
require_start_model() {
  local dir="$1" entry want have
  for entry in "${STARTING_MODEL_SHA256[@]}"; do
    [[ "${entry%:*}" == "${dir%/}" ]] || continue
    want="${entry##*:}"
    have="$(sha256sum "${dir}/ft_model.pk" 2>/dev/null | cut -d' ' -f1)"
    [[ "${have}" == "${want}" ]] && { echo "starting model ${dir} (sha256 ${want:0:16}) verified"; return 0; }
    echo "FAIL: starting model ${dir}/ft_model.pk has sha256 '${have:-missing}', recorded ${want}" >&2; return 8
  done
  echo "NOTE: initializer ${dir} is not a recorded campaign starting model (branch-7 or a later round)" >&2
}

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

# use_campaign_model [--pattern afm_sublattice|random_signs] FILE KEY.PATH [ELEMENT ...]: put the campaign's one MLIP model into the mlip block at KEY.PATH
# of a rendered config (stages/apply_mlip_model.py). Every MLIP stage and the qualification call it, so the model
# that was qualified is the model that runs, with the same conditioning.
#   MATSIM_HYDRAGNN_LOGDIR / MATSIM_HYDRAGNN_CHECKPOINT  model files
#   MATSIM_HYDRAGNN_NEWHEAD        newhead.json of a fine-tuned head, when not <logdir>/newhead.json (#101/#102/#144)
#   MATSIM_MLIP_MAGNETIC_MOMENTS   e.g. "Cr=<muB>" for a model with moment inputs (no default; DFT-sourced)
#   --pattern                      the stage's per-site moment signs (apply_mlip_model.py --moment-pattern);
#                                  MATSIM_MLIP_DLM_SEED seeds random_signs (default 7)
# Pretrained branch-7 keeps spin 1.0; a fine-tuned head uses the spin recorded in its newhead.json.
# Exit 9: the model takes moment inputs, the config holds a magnetizable element and no moment was given.
use_campaign_model() {
  local pat=()
  [[ "${1:-}" == --pattern ]] && { pat=(--moment-pattern "$2"); shift 2; }
  local f="$1" k="$2"; shift 2
  "${MATSIM_PY}" "${STAGE_DIR}/apply_mlip_model.py" "${f}" "${k}" "${pat[@]}" --elements "$@" || exit $?
}
# campaign_model_is_magnetic: prints 1 when the model's newhead.json records moment inputs, else 0.
campaign_model_is_magnetic() {
  "${MATSIM_PY}" "${STAGE_DIR}/apply_mlip_model.py" --describe | "${MATSIM_PY}" -I -c 'import json,sys;print(int(json.load(sys.stdin).get("magnetic",False)))'
}

# eval_mlip_config FILE: the mlip block of the current model that mlip_qualification qualifies and
# require_qualified_model verifies, built one way for both.
eval_mlip_config() {
  printf 'mlip:\n  backend: hydragnn\n  logdir: %s\n  device: cpu\n  precision: fp64\n  max_neighbours: %s\n  spin: 1.0\n' \
    "${MATSIM_HYDRAGNN_LOGDIR:-/unset-for-plan}" "${MATSIM_HYDRAGNN_MAX_NEIGHBOURS:-80}" > "$1"
  if [[ -n "${MATSIM_HYDRAGNN_CHECKPOINT:-}" ]]; then printf '  checkpoint: %s\n' "${MATSIM_HYDRAGNN_CHECKPOINT}" >> "$1"; fi
  use_campaign_model "$1" mlip
}

# require_qualified_model: in run/dispatch mode (RUN=1 or DISPATCH=1) refuse to use the model unless the
# record written by mlip_qualification.sh (engine mlip_qualify.py) passed for exactly these model files.
# No skip switch: requalify after any change to the checkpoint. Plan mode (default) does not call the model.
# Exit 8: record missing, failed, or made for another model.
require_qualified_model() {
  [[ "${RUN:-0}" == 1 || "${DISPATCH:-0}" == 1 ]] || return 0
  local dest="${OUTPUT_DIR}/mlip-qualification" q=scripts/diagnostics/mlip_qualify.py
  [[ -f "${q}" ]] || { echo "FAIL: engine checkout has no ${q}; the pin must include the model gate" >&2; exit 8; }
  if [[ ! -f "${dest}/mlip-eval.yaml" || ! -f "${dest}/model-qualification.json" ]]; then
    if [[ "${ALLOW_UNQUALIFIED_MLIP:-0}" == 1 ]]; then
      echo "WARNING: EXPLORATORY UNQUALIFIED MLIP run: no passing qualification record; result is not design-basis" >&2
      write_unqualified_model_record "qualification record missing"
      return 0
    fi
    echo "FAIL: no model record in ${dest}; run mlip_qualification with RUN=1 MATSIM_HYDRAGNN_GATE=1 first" >&2; exit 8
  fi
  "${MATSIM_PY}" -I -c 'import json,sys
record=json.load(open(sys.argv[1]))
checks=[row for row in record.get("checks",[]) if row.get("name")=="W vacancy migration"]
sys.exit(0 if checks and all(row.get("passed") for row in checks) else "FAIL: qualification record lacks a passing W vacancy migration check")' "${dest}/model-qualification.json" \
    || {
      if [[ "${ALLOW_UNQUALIFIED_MLIP:-0}" == 1 ]]; then
        write_unqualified_model_record "vacancy migration qualification missing or failed"
        return 0
      fi
      exit 8
    }
  "${MATSIM_PY}" "${q}" verify --mlip-config "${dest}/mlip-eval.yaml" --record "${dest}/model-qualification.json" \
    || {
      if [[ "${ALLOW_UNQUALIFIED_MLIP:-0}" == 1 ]]; then
        echo "WARNING: EXPLORATORY UNQUALIFIED MLIP run: qualification failed; result is not design-basis" >&2
        write_unqualified_model_record "qualification failed or model identity mismatch"
        return 0
      fi
      echo "FAIL: model not qualified (see above)" >&2; exit 8;
    }
  # The model this stage will run (current-model.env or the environment) must be the qualified one too.
  local cur; cur="$(mktemp "${TMPDIR:-/tmp}/mlip-current.XXXXXX.yaml")"
  eval_mlip_config "${cur}"
  "${MATSIM_PY}" "${q}" verify --mlip-config "${cur}" --record "${dest}/model-qualification.json" \
    || {
      rm -f "${cur}"
      if [[ "${ALLOW_UNQUALIFIED_MLIP:-0}" == 1 ]]; then
        echo "WARNING: EXPLORATORY UNQUALIFIED MLIP run: active model differs from qualification candidate; result is not design-basis" >&2
        write_unqualified_model_record "active model differs from qualification candidate"
        return 0
      fi
      echo "FAIL: the model this stage would run is not the qualified one; rerun mlip_qualification" >&2; exit 8;
    }
  rm -f "${cur}"
}

write_unqualified_model_record() {
  local reason="$1" stage_name
  stage_name="$(basename "$0" .sh)"
  REASON="${reason}" STAGE_NAME="${stage_name}" "${MATSIM_PY}" - <<'PY'
import datetime, hashlib, json, os, pathlib
dest = pathlib.Path(os.environ['OUTPUT_DIR'], 'exploratory-mlip', os.environ['STAGE_NAME'] + '.json')
dest.parent.mkdir(parents=True, exist_ok=True)
record = pathlib.Path(os.environ['OUTPUT_DIR'], 'mlip-qualification', 'model-qualification.json')
files = {}
for p in (pathlib.Path(os.environ.get('MATSIM_HYDRAGNN_LOGDIR', '')) / os.environ.get('MATSIM_HYDRAGNN_CHECKPOINT', 'ft_model.pk'),
          pathlib.Path(os.environ.get('MATSIM_HYDRAGNN_LOGDIR', '')) / 'newhead.json'):
    if p.is_file(): files[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
prior = json.loads(record.read_text()) if record.is_file() else None
data = {'status': 'EXPLORATORY_UNQUALIFIED', 'reason': os.environ['REASON'],
  'stage': os.environ['STAGE_NAME'],
        'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'model_files_sha256': files, 'qualification_record': prior}
dest.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
PY
  export EXPLORATORY_MLIP=1
  echo "EXPLORATORY_MLIP=1 stage=${stage_name}; see ${OUTPUT_DIR}/exploratory-mlip/${stage_name}.json" >&2
}

# ai4s_job_wrap STAGE: with AI4S_TELEMETRY=omnistat, AI4S_JOB_WRAP becomes the Omnistat wrapper to put before the job script of an sbatch line.
ai4s_job_wrap() {
  AI4S_JOB_WRAP=()
  [[ "${AI4S_TELEMETRY:-none}" == omnistat ]] || return 0
  export AI4S_REPO_ROOT="$(cd "${STAGE_DIR}/../../.." && pwd)" AI4S_STAGE_ID="$1" AI4S_TELEMETRY_ROOT="${AI4S_TELEMETRY_ROOT:-${OUTPUT_DIR}/telemetry}"
  AI4S_JOB_WRAP=("${AI4S_REPO_ROOT}/tools/hpc/telemetry_job.sh")
}

# Restart helpers. step_done DIR: DIR/.complete exists (the step finished and is reused on a re-run).
# step_complete DIR: write the marker. step_restart DIR: remove a partial DIR (no marker) so a re-run starts it clean.
step_done() { [[ -f "$1/.complete" ]]; }
step_complete() { date -u +%Y-%m-%dT%H:%M:%SZ > "$1/.complete"; }
step_restart() {
  if [[ -e "$1" ]] && ! step_done "$1"; then
    echo "NOTE: $1 is from an interrupted run (no .complete); moving it to $1.partial-$(date +%s) and redoing the step" >&2
    mv "$1" "$1.partial-$(date +%s)"
  fi
}
