#!/usr/bin/env bash
# Resolve a layered campaign (site overlay + campaign.yaml + CLI env), verify the
# pinned engine commit, export the deployment env, and PRINT the sbatch command.
# Dry-run is the default: nothing is submitted unless --submit is given.
#
#   ACCOUNT=csc709 MATSIM_AGENTS_REPO=/path/to/matsim-agents \
#     tools/hpc/campaign_launch.sh campaigns/w-alloy-lux/campaign.yaml --stage offline_checks
#
# Precedence: site overlay < campaign.yaml < CLI environment (a variable already
# set in your shell wins). The engine pin and physics values are NOT overridable.
# The Slurm account is read from the env var named by the site overlay
# (scheduler.account.param, e.g. ACCOUNT) and passed as `sbatch -A "$ACCOUNT"`.
# API keys are never printed: only the key length is shown.
set -euo pipefail

usage() {
  cat <<'USAGE'
usage: campaign_launch.sh <campaign.yaml> [--stage ID] [--nodes N] [--time HH:MM:SS]
                          [--output-dir DIR] [--submit]
Env: ACCOUNT (site account param; default csc709, or ven136), MATSIM_AGENTS_REPO (engine checkout),
     AI4S_PYTHON (python with jsonschema+PyYAML; default .venv/bin/python or python3),
     AI4S_ALLOW_DIRTY_ENGINE=1 (accept tracked local changes in the engine checkout),
     AI4S_MONITOR_URL (campaign monitor base URL; the engine then reports events to it),
     AI4S_TELEMETRY (none|omnistat for this launch; default: the stage's telemetry setting from the site, campaign and stage),
     AI4S_TELEMETRY_INTERVAL (Omnistat sampling interval in seconds; default: the stage's interval_s from the same settings).
USAGE
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

campaign=""
stage=""
nodes=""
walltime=""
outdir=""
submit=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --stage) stage="${2:?--stage needs an id}"; shift 2 ;;
    --nodes) nodes="${2:?--nodes needs a number}"; shift 2 ;;
    --time) walltime="${2:?--time needs HH:MM:SS}"; shift 2 ;;
    --output-dir) outdir="${2:?--output-dir needs a path}"; shift 2 ;;
    --submit) submit=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) campaign="$1"; shift ;;
  esac
done
[ -n "${campaign}" ] || { usage >&2; exit 2; }
[ -f "${campaign}" ] || { echo "campaign file not found: ${campaign}" >&2; exit 2; }

PY="${AI4S_PYTHON:-}"
if [ -z "${PY}" ]; then
  if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then PY="${REPO_ROOT}/.venv/bin/python"; else PY="python3"; fi
fi
export PYTHONPATH="${REPO_ROOT}/tools${PYTHONPATH:+:${PYTHONPATH}}"
render() { "${PY}" -W ignore::RuntimeWarning -m ai4s_validate.campaign_render "${campaign}" "$@"; }

"${PY}" -c 'import jsonschema, yaml' 2>/dev/null \
  || { echo "need python with jsonschema and PyYAML (set AI4S_PYTHON or run make check once)" >&2; exit 2; }

# 1. Validate the layers (schema, no physics values, bindings resolve, ...).
if ! "${PY}" -W ignore::RuntimeWarning -c '
import sys
from pathlib import Path
from ai4s_validate.campaigns import check_campaigns
res = check_campaigns(Path(sys.argv[1]))
for f in res.errors:
    print(f"{f.code}: {f.file}: {f.message}", file=sys.stderr)
sys.exit(1 if res.errors else 0)' "${REPO_ROOT}"; then
  echo "campaign/site validation failed" >&2
  exit 2
fi

# 1b. LLM binding selection (MATSIM_LLM_BINDING overrides llm.default); fail clearly on an unknown binding
# or a selected binding (e.g. custom) whose required env vars are unset.
render get name >/dev/null || { echo "LLM binding selection failed (see error above)" >&2; exit 2; }

# 2. Engine pin: refuse to run unless the checkout is exactly at engine.commit.
pin="$(render get engine.commit)"
: "${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO to a matsim-agents checkout at ${pin}}"
head="$(git -C "${MATSIM_AGENTS_REPO}" rev-parse HEAD 2>/dev/null)" \
  || { echo "MATSIM_AGENTS_REPO is not a git checkout: ${MATSIM_AGENTS_REPO}" >&2; exit 3; }
if [ "${head}" != "${pin}" ]; then
  echo "ENGINE PIN MISMATCH: campaign pins ${pin}" >&2
  echo "                     checkout is at ${head}" >&2
  echo "fix: git -C \"\$MATSIM_AGENTS_REPO\" checkout ${pin}  (or bump engine.commit in the campaign)" >&2
  exit 3
fi
if [ -n "$(git -C "${MATSIM_AGENTS_REPO}" status --porcelain --untracked-files=no)" ] \
   && [ "${AI4S_ALLOW_DIRTY_ENGINE:-0}" != "1" ]; then
  echo "engine checkout has tracked local changes; the pin would not describe what runs" >&2
  echo "commit/stash them, or set AI4S_ALLOW_DIRTY_ENGINE=1 to accept (recorded below)" >&2
  exit 3
fi
echo "engine pin ok: ${pin}"

# 3. Export the deployment env (CLI environment wins over site/campaign values).
# Summarize BEFORE exporting so sources show what the caller set versus what Studio rendered.
summary_text="$(render summary)"
eval "$(render env)"

# 4. Account (per-job parameter) and key (length only).
account_param="$(render get scheduler.account.param)"
allowed="$(render get scheduler.account.allowed | tr -d '[]"' | tr ',' ' ')"
account="${!account_param:-}"
account_src="env \$${account_param}"
if [ -z "${account}" ]; then  # fall back to the site default (still passed as sbatch -A, never an #SBATCH literal)
  account="$(render get scheduler.account.default 2>/dev/null || true)"
  account_src="site default (override with ${account_param}=<allowed>)"
fi
account_note=""
if [ -z "${account}" ]; then
  account_note="warning: \$${account_param} is not set; set it to one of: ${allowed}"
else
  case " ${allowed} " in
    *" ${account} "*) ;;
    *) echo "account '${account}' is not in the site allowlist (${allowed})" >&2; exit 2 ;;
  esac
fi
# The key variable is the active LLM binding's (AI4S_LLM_KEY_ENV from the rendered env: IGNITE_TOKEN for muse-spark and ml4, AMSC_TOKEN for the
# claude-*-amazon bindings, MATSIM_VLLM_API_KEY for `custom`); a file-backed key is the binding's file variable (default <KEY ENV>_FILE).
# Only names and the length are printed, never a value.
# Always derived here (never inherited from the caller): a stale AI4S_LLM_KEY_ENV from an earlier shell must not point at another binding's key.
key_bind="$(render get default_binding 2>/dev/null || true)"
key_env=""; key_file_env=""
if [ -n "${key_bind}" ] && [ "${key_bind}" != "None" ]; then
  key_env="$(render get "bindings.${key_bind}.key_env" 2>/dev/null || true)"
  key_file_env="$(render get "bindings.${key_bind}.key_file_env" 2>/dev/null || true)"
fi
[ -n "${key_env}" ] && [ "${key_env}" != "None" ] || key_env="MATSIM_VLLM_API_KEY"
[ -n "${key_file_env}" ] && [ "${key_file_env}" != "None" ] || key_file_env="${key_env}_FILE"
[ "${key_env}" != "MATSIM_VLLM_API_KEY" ] || key_file_env="MATSIM_VLLM_KEY_FILE"
export AI4S_LLM_KEY_ENV="${key_env}" AI4S_LLM_KEY_FILE_ENV="${key_file_env}"
key_len=0
if [ -n "${!key_env:-}" ]; then
  key_len="$(printf '%s' "${!key_env}" | wc -c)"
  key_src="env ${key_env}"
elif [ -n "${!key_file_env:-}" ] && [ -r "${!key_file_env}" ]; then
  key_len="$(tr -d '\n' < "${!key_file_env}" | wc -c)"
  key_src="file named by ${key_file_env} (becomes ${key_env} for the stage)"
else
  key_src="unset (set ${key_env} or ${key_file_env} before a real run)"
fi
if [ "${key_env}" != "MATSIM_VLLM_API_KEY" ] && [ "${key_len}" -eq 0 ] && { [ -n "${MATSIM_VLLM_API_KEY:-}" ] || [ -n "${MATSIM_VLLM_KEY_FILE:-}" ]; }; then
  key_src="${key_src}; note: MATSIM_VLLM_API_KEY / MATSIM_VLLM_KEY_FILE are set but the active binding reads ${key_env} (they are used only by the custom binding)"
fi

# 5. Resolve the stage.
partition="$(render get scheduler.partition)"
gpus="$(render get scheduler.gpus_per_node)"
nodes_cli="${nodes}"; walltime_cli="${walltime}"   # explicit --nodes/--time win over an exported NODES/WALLTIME for wrapper stages
nodes="${nodes:-$(render get allocation_nodes)}"
script=""
mode="sbatch"
sif_missing=0
if [ -n "${stage}" ]; then
  stage_json="$(render get stages | "${PY}" -c '
import json, sys
want = sys.argv[1]
for s in json.load(sys.stdin):
    if s["id"] == want:
        print(json.dumps(s)); break
else:
    sys.exit(1)' "${stage}")" || { echo "unknown stage: ${stage}" >&2; exit 2; }
  field() { printf '%s' "${stage_json}" | "${PY}" -c 'import json,sys; v=json.load(sys.stdin).get(sys.argv[1]); print("" if v is None else v)' "$1"; }
  if [ "$(field requires_flag)" = "resources.dft.enabled" ] && [ "$(render get dft_enabled)" != "True" ]; then
    echo "stage ${stage} is gated by resources.dft.enabled (currently false); not launching" >&2
    exit 4
  fi
  script="$(field script)"
  walltime="${walltime:-$(field walltime)}"
  mode="$(field mode)"
  if [ -z "${mode}" ]; then
    if [ "$(field compute)" = "True" ]; then mode="sbatch"; else mode="login"; fi
  fi
  blocked_reason="$(field blocked)"
  if [ -n "${blocked_reason}" ]; then
    echo "stage ${stage} is declared BLOCKED: ${blocked_reason}" >&2
    exit 5
  fi
fi

# Telemetry for the stage's jobs: the caller's AI4S_TELEMETRY wins, else the site, campaign and stage setting (render telemetry STAGE).
if [ -n "${stage}" ]; then
  read -r tel_source tel_interval <<<"$(render telemetry "${stage}" 2>/dev/null || echo none)"
  export AI4S_TELEMETRY="${AI4S_TELEMETRY:-${tel_source:-none}}"
  [ -z "${tel_interval:-}" ] || export AI4S_TELEMETRY_INTERVAL="${AI4S_TELEMETRY_INTERVAL:-${tel_interval}}"
fi

# 5b. Container image: report a missing SIF and print the pull command (never pulls here).
# A site may declare no containers: container info is then {} and every field below is empty.
container_json="$(render get container)"
cfield() { printf '%s' "${container_json}" | "${PY}" -c 'import json,sys; v=json.load(sys.stdin).get(sys.argv[1]); print("" if v is None else v)' "$1"; }
sif="$(cfield sif)"
# login-node stages use MATSIM_PY, not the container
if [ -n "${sif}" ] && [ "${mode}" != "login" ]; then
  if [ -f "${sif}" ]; then
    echo "sif ok: ${sif}"
  else
    image="$(cfield image)"
    fb_image="$(cfield fallback_image)"
    fb_sif="$(cfield fallback_sif)"
    cache="$(cfield cache_dir)"
    echo "SIF MISSING: ${sif}"
    echo "  pull on a LOGIN node (~20 GB; takes a while; keep caches off NFS home if quota is tight):"
    echo "  mkdir -p \"$(dirname "${sif}")\" \"${cache}/.apptainer-cache\" \"${cache}/.tmp\" && \\"
    echo "  APPTAINER_CACHEDIR=\"${cache}/.apptainer-cache\" APPTAINER_TMPDIR=\"${cache}/.tmp\" apptainer pull \"${sif}\" ${image}"
    echo "  fallback only if that pull fails:"
    echo "  APPTAINER_CACHEDIR=\"${cache}/.apptainer-cache\" APPTAINER_TMPDIR=\"${cache}/.tmp\" apptainer pull \"${fb_sif}\" ${fb_image}  # then export MATSIM_SIF=${fb_sif}"
    sif_missing=1
  fi
fi
if [ "${mode}" != "login" ]; then
overlays_needed="$(printf '%s' "${container_json}" | "${PY}" -c '
import json, sys
for name, ov in (json.load(sys.stdin).get("overlays") or {}).items():
    if ov.get("needed"):
        print(name, ov.get("path") or "")')"
while read -r ov_name ov_path; do
  [ -n "${ov_name}" ] || continue
  if [ -z "${ov_path}" ] || [ ! -f "${ov_path}" ]; then
    echo "overlay '${ov_name}' needed by an active stage but missing (${ov_path:-unset}); set its env var (see sites file) or build it"
  fi
done <<< "${overlays_needed}"
fi

# 6. Report.
echo "${summary_text}"
echo "account: ${account:-<unset>} [${account_src}] (sbatch -A \"\$${account_param}\"); allowed: ${allowed}"
[ -z "${account_note}" ] || echo "${account_note}"
echo "llm key: ${key_src}; length ${key_len}"
tmp_plan="$(mktemp)"
tmp_launch_plan="$(mktemp)"
trap 'rm -f "${tmp_plan}" "${tmp_launch_plan}"' EXIT
render resources > "${tmp_plan}"
export RENDERED_PLAN="${tmp_plan}" ALLOC_NODES="${nodes}"
plan_rejected=0
if command -v matsim-agents >/dev/null 2>&1; then
  echo "engine resources validation:"
  if ! matsim-agents resources validate "${tmp_plan}" --nodes "${nodes}"; then
    plan_rejected=1
    echo "  (engine rejected the rendered plan; see above; --submit is refused)"
  fi
else
  echo "engine resources validation skipped: matsim-agents CLI not on PATH (run: matsim-agents resources validate <plan>)"
fi

# 7. Print (and, with --submit, run) the stage command.
export PROJECT_ROOT="${MATSIM_AGENTS_REPO}"
# Engine event reporting (docs/campaign-monitor.md); nothing is exported when AI4S_MONITOR_URL is unset.
if [ -n "${AI4S_MONITOR_URL:-}" ]; then
  export MATSIM_MONITOR_URL="${AI4S_MONITOR_URL}"
  export MATSIM_MONITOR_CAMPAIGN="${AI4S_MONITOR_CAMPAIGN:-$(basename "$(cd "$(dirname "${campaign}")" && pwd)")}"
  [ -z "${stage}" ] || export MATSIM_MONITOR_STAGE="${stage}"
  [ -z "${AI4S_MONITOR_TOKEN:-}" ] || export MATSIM_MONITOR_TOKEN="${AI4S_MONITOR_TOKEN}"
fi
[ -z "${outdir}" ] || export OUTPUT_DIR="${outdir}"
build_sbatch() {  # $1 = account value or literal text
  cmd=(sbatch --parsable -A "$1" -p "${partition}" -N "${nodes}" "--gpus-per-node=${gpus}" --exclusive)
  [ -z "${walltime}" ] || cmd+=(-t "${walltime}")
  [ -z "${outdir}" ] || cmd+=("--export=ALL,OUTPUT_DIR=${outdir}")
}
if [ -z "${script}" ]; then
  [ -z "${stage}" ] || echo "stage ${stage}: script is a declared TODO (no Studio launcher integrated yet)"
  mode="sbatch"
  script="<stage-script>"
fi
acct_prefix=""
[ -z "${account}" ] || [ -n "${!account_param:-}" ] || acct_prefix="${account_param}=${account} "  # account came from the site default
echo "stage mode: ${mode}"
echo "telemetry: ${AI4S_TELEMETRY:-none}${AI4S_TELEMETRY_INTERVAL:+ every ${AI4S_TELEMETRY_INTERVAL} s}"
# Wrapper stages build their own sbatch line from NODES and WALLTIME (launch-plan workloads row, else the wrapper's literals).
# NODES: forward ONLY what the user set (--nodes, else an exported NODES). The campaign allocation_nodes is the campaign allocation, not
# the shape of this stage, and as an explicit value it would override the workloads row (e.g. 128 atoms x 4 k-points = 1 node).
# WALLTIME: an explicit --time, else the resolved campaign/stage value unless the caller already exported WALLTIME.
fwd_nodes="${nodes_cli:-${NODES:-}}"
fwd_walltime="${walltime_cli}"; [ -n "${walltime_cli}" ] || [ -n "${WALLTIME:-}" ] || fwd_walltime="${walltime}"
case "${mode}" in
  sbatch) build_sbatch "\$${account_param}"; echo "sbatch command (dry run):"
          if [ "${AI4S_TELEMETRY:-none}" = omnistat ]; then echo "  ${acct_prefix}${cmd[*]} tools/hpc/telemetry_job.sh ${script}"; else echo "  ${acct_prefix}${cmd[*]} ${script}"; fi ;;
  login)  echo "login-node command (dry run):"; echo "  ${script}" ;;
  wrapper) echo "wrapper command (dry run; the wrapper itself prints or submits):"
           echo "  ACCOUNT=\"$([ -n "${acct_prefix}" ] && echo "${account}" || echo "\$${account_param}")\"${fwd_nodes:+ NODES=${fwd_nodes}}${fwd_walltime:+ WALLTIME=${fwd_walltime}} ${script}   # SUBMIT=1 is added only with --submit" ;;
esac

if [ "${submit}" -eq 1 ]; then
  [ "${script}" != "<stage-script>" ] || { echo "refusing --submit: no stage script" >&2; exit 4; }
  [ -f "${REPO_ROOT}/${script}" ] || { echo "refusing --submit: ${script} not found" >&2; exit 4; }
  [ "${plan_rejected}" -eq 0 ] || { echo "refusing --submit: the engine rejected the rendered resource plan" >&2; exit 4; }
  # A file-backed key (the binding's <KEY ENV>_FILE) becomes the binding's key variable for the stage; never printed.
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/tools/hpc/load_llm_key.sh"
  if [ -n "${OUTPUT_DIR:-}" ] && [ -n "${stage}" ]; then
    stage_hours="$(field node_hours)"
    if [ -n "${stage_hours}" ] && [ "${mode}" != "wrapper" ] && [ "${BUDGET_RESERVED:-0}" != 1 ]; then
      reserve_py="${AI4S_PYTHON:-${REPO_ROOT}/.venv/bin/python}"
      PYTHONPATH="${REPO_ROOT}/tools" "${reserve_py}" -m campaign_agents reserve "${campaign}" \
        --output-dir "${OUTPUT_DIR}" --scope "${stage}" --node-hours "${stage_hours}" \
        || { echo "refusing --submit: budget reservation failed" >&2; exit 6; }
    fi
  fi
  case "${mode}" in
    sbatch)
      [ -n "${account}" ] || { echo "refusing --submit: \$${account_param} is not set" >&2; exit 2; }
      build_sbatch "${account}"
      [ -z "${SLURM_DEPENDENCY:-}" ] || cmd+=("--dependency=${SLURM_DEPENDENCY}" --kill-on-invalid-dep=yes)
      # With AI4S_TELEMETRY=omnistat the stage job runs inside the Omnistat wrapper, as the STAGE_AS_JOB jobs below do.
      wrap=()
      if [ "${AI4S_TELEMETRY:-none}" = omnistat ]; then
        export AI4S_REPO_ROOT="${REPO_ROOT}" AI4S_STAGE_ID="${stage}" AI4S_TELEMETRY_ROOT="${AI4S_TELEMETRY_ROOT:-${OUTPUT_DIR:-${PWD}}/telemetry}"
        wrap=("${REPO_ROOT}/tools/hpc/telemetry_job.sh")
      fi
      exec "${cmd[@]}" ${wrap[@]+"${wrap[@]}"} "${REPO_ROOT}/${script}" ;;
    login)
      if [ "${STAGE_AS_JOB:-0}" = 1 ]; then
        # An MLIP stage as its own small GPU job (not on the driver's node); the script runs inside it.
        [ -n "${account}" ] || { echo "refusing --submit: \$${account_param} is not set" >&2; exit 2; }
        sb=(sbatch --parsable -A "${account}" -p "${partition}" -N "${STAGE_JOB_NODES:-1}" "--gpus-per-node=${gpus}"
            --exclusive -t "${STAGE_JOB_WALLTIME:-04:00:00}" "--time-min=${STAGE_JOB_TIME_MIN:-${STAGE_JOB_WALLTIME:-04:00:00}}"
            -J "${SLURM_JOB_PREFIX:-walloy}-${stage}" -o "${OUTPUT_DIR}/logs/${stage}-%j.out" -e "${OUTPUT_DIR}/logs/${stage}-%j.err"
            "--export=ALL,OUTPUT_DIR=${OUTPUT_DIR},PERF_DIR=${OUTPUT_DIR}/agents/performance/gpu/${stage}")
        [ -z "${SLURM_DEPENDENCY:-}" ] || sb+=("--dependency=${SLURM_DEPENDENCY}" --kill-on-invalid-dep=yes)
        mkdir -p "${OUTPUT_DIR}/logs"
        # Max's 1 s rocm-smi wrapper is opt-in (AI4S_GPU_WRAPPER=1); the default is Studio's Omnistat policy (tools/hpc/telemetry.sh).
        wrap=(); [ "${AI4S_GPU_WRAPPER:-0}" != 1 ] || wrap=("${REPO_ROOT}/campaigns/w-alloy-lux/stages/gpu_telemetry_job.sh")
        # With AI4S_TELEMETRY=omnistat the stage job runs inside the Omnistat wrapper, one database per job under the campaign root.
        if [ "${AI4S_TELEMETRY:-none}" = omnistat ]; then
          export AI4S_REPO_ROOT="${REPO_ROOT}" AI4S_STAGE_ID="${stage}" AI4S_TELEMETRY_ROOT="${AI4S_TELEMETRY_ROOT:-${OUTPUT_DIR}/telemetry}"
          wrap=("${REPO_ROOT}/tools/hpc/telemetry_job.sh" ${wrap[@]+"${wrap[@]}"})
        fi
        job="$("${sb[@]}" ${wrap[@]+"${wrap[@]}"} "${REPO_ROOT}/${script}")" || exit 1
        echo "submitted job ${job}"
        exit 0
      fi
      exec "${REPO_ROOT}/${script}" ;;
    wrapper)
      [ -n "${account}" ] || { echo "refusing --submit: \$${account_param} is not set" >&2; exit 2; }
      # The wrapper reads node count / npool / walltime / partition from the rendered launch plan (an explicit NODES/WALLTIME/NPOOL wins).
      # AI4S_PYTHON lets the wrapper render the site launch values (LUX_SITE_VALUES, read by lux-qe-env.sh in the job) next to the Slurm logs.
      render launch-plan --out "${tmp_launch_plan}" >/dev/null && export LAUNCH_PLAN="${tmp_launch_plan}"
      export AI4S_PYTHON="${PY}"
      [ -z "${fwd_nodes}" ] || export NODES="${fwd_nodes}"
      [ -z "${fwd_walltime}" ] || export WALLTIME="${fwd_walltime}"
      rc=0; ACCOUNT="${account}" SUBMIT=1 "${REPO_ROOT}/${script}" || rc=$?   # no exec: the EXIT trap removes the temp plan files
      exit "${rc}" ;;
  esac
fi
