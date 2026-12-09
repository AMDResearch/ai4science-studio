#!/usr/bin/env bash
set -euo pipefail
source "${HOME}/.bashrc" >/dev/null 2>&1
repo="$(cd "${SLURM_SUBMIT_DIR:?submit from the ai4science-studio checkout}" && pwd -P)"
[[ -f "${repo}/campaigns/w-alloy-lux/campaign.yaml" ]] || { echo "submit from the ai4science-studio checkout" >&2; exit 2; }
engine="${repo}/../matsim-agents"
root="${repo}/../runs/walloy-full-campaign-20261208"
export MATSIM_AGENTS_REPO="${engine}" MATSIM_PY="${engine}/.venv/bin/python"
export AI4S_PYTHON="${repo}/../ci-venv/bin/python" ACCOUNT=lrn130 XALT_EXECUTABLE_TRACKING=no
export PYTHONPATH="${repo}/tools:${engine}/src${PYTHONPATH:+:${PYTHONPATH}}"
cd "${repo}"
deadline=$((SECONDS + 81000))
while ((SECONDS < deadline)); do
  "${MATSIM_PY}" -m campaign_agents hypotheses campaigns/w-alloy-lux/campaign.yaml --output-dir "${root}"
  if "${MATSIM_PY}" - "${root}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1]) / "hypotheses"
cycles = sorted(root.glob("cycle-*/H*/run/agents/state.json"))
if not cycles:
    raise SystemExit(1)
latest = max(int(path.parts[-5].split("-")[1]) for path in cycles)
states = [json.loads(path.read_text())["stages"] for path in cycles if f"cycle-{latest:03d}" in str(path)]
complete = len(states) == 10 and all(stage.get("material_classification", {}).get("state") == "done" for stage in states)
raise SystemExit(0 if latest == 3 and complete else 1)
PY
  then
    echo "campaign complete"
    exit 0
  fi
  sleep 120
done
scontrol requeue "${SLURM_JOB_ID:?driver must run under Slurm}"