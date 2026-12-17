#!/usr/bin/env bash
# S3: golden snapshot of the rendered campaign output and of the campaign_launch.sh dry run for EVERY stage of every
# campaign. No matsim-agents checkout, no Slurm, no compute: the matsim-agents pin check is satisfied by a fake `git` that
# reports HEAD == engine.commit for the fake matsim-agents path only (every other git call goes to the real git).
#
#   tools/regress/golden_launch.sh            compare with tests/golden/launch (exit 1 on any difference)
#   tools/regress/golden_launch.sh --update   rewrite the goldens
#
# Pinned environment (env -i): HOME=/fake home, ACCOUNT=csc709, MATSIM_AGENTS_REPO=<fake>, no API key, no MATSIM_LLM_BINDING
# (so the campaign's own llm.default is what is snapshotted), no AI4S_* overrides. Absolute paths are normalised to <REPO>,
# <ENGINE>, <HOME>. The matsim-agents pin appears in the goldens ("engine pin ok: <sha>"), so a pin bump shows up as that line.
set -euo pipefail
# shellcheck source=tools/regress/_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
regress_parse_args launch "$@"

FAKE_HOME="${SCRATCH}/home"; FAKE_ENGINE="${SCRATCH}/engine/matsim-agents"; FAKE_BIN="${SCRATCH}/bin"
mkdir -p "${FAKE_HOME}" "${FAKE_ENGINE}" "${FAKE_BIN}" "${SCRATCH}/out"
REAL_GIT="$(command -v git)"
cat > "${FAKE_BIN}/git" <<SHIM
#!/bin/bash
# regress shim: pretend the fake matsim-agents checkout is a clean checkout at \${FAKE_ENGINE_HEAD}
if [ "\${1:-}" = "-C" ] && [ "\${2:-}" = "${FAKE_ENGINE}" ]; then
  case "\${3:-}" in
    rev-parse) echo "\${FAKE_ENGINE_HEAD}"; exit 0 ;;
    status) exit 0 ;;
  esac
fi
exec "${REAL_GIT}" "\$@"
SHIM
chmod +x "${FAKE_BIN}/git"

# Tools needed by the launcher itself (coreutils, python via AI4S_PYTHON) come from /usr/bin:/bin.
base_env=(env -i PATH="${FAKE_BIN}:/usr/bin:/bin" HOME="${FAKE_HOME}" LANG=C LC_ALL=C TMPDIR="${SCRATCH}"
          ACCOUNT=csc709 MATSIM_AGENTS_REPO="${FAKE_ENGINE}" AI4S_PYTHON="${AI4S_PYTHON}" PYTHONDONTWRITEBYTECODE=1
          PYTHONPATH="${REGRESS_ROOT}/tools")
render() { "${base_env[@]}" "${AI4S_PYTHON}" -W ignore::RuntimeWarning -m ai4s_validate.campaign_render "$@"; }

cd "${REGRESS_ROOT}"
n=0
for cfile in campaigns/*/campaign.yaml; do
  c="$(basename "$(dirname "${cfile}")")"
  mkdir -p "${SCRATCH}/out/${c}"
  # (a) renderer outputs
  for what in summary env resources; do
    render "${cfile}" "${what}" 2>&1 | regress_normalise > "${SCRATCH}/out/${c}/render-${what}.txt" || true
  done
  render "${cfile}" get stages 2>&1 | "${AI4S_PYTHON}" -m json.tool 2>&1 | regress_normalise > "${SCRATCH}/out/${c}/render-stages.json" || true  # pretty-printed: one stage field per line
  head_sha="$(render "${cfile}" get engine.commit)"
  stages="$(render "${cfile}" get stages | "${AI4S_PYTHON}" -c 'import json,sys; [print(s["id"]) for s in json.load(sys.stdin)]')"
  # (b) launcher dry run: campaign summary (no stage) and every stage. Output + exit code are the golden.
  for st in "" ${stages}; do
    name="launch-${st:-_nostage}"
    args=("${cfile}"); [ -z "${st}" ] || args+=(--stage "${st}")
    (  # independent dry runs: run in parallel (each spends ~2 s in Python start-up)
      rc=0
      "${base_env[@]}" FAKE_ENGINE_HEAD="${head_sha}" "${REGRESS_ROOT}/tools/hpc/campaign_launch.sh" "${args[@]}" > "${SCRATCH}/raw-${c}-${name}" 2>&1 || rc=$?
      { cat "${SCRATCH}/raw-${c}-${name}"; echo "[exit ${rc}]"; } | regress_normalise > "${SCRATCH}/out/${c}/${name}.txt"
    ) &
    n=$((n + 1))
  done
done
wait
regress_finish "S3 golden_launch (${n} launcher dry runs)"
