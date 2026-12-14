#!/usr/bin/env bash
# S5: golden of the W-alloy QE inputs the pinned matsim-agents generates (login CPU, ~30 s; no Slurm, no compute).
#   (a) HASH MANIFEST + readable headers of the CURRENT generated inputs: kconv k4/k6/k8 (128 atoms) and the full set
#       (18 entries: 15 SCF + 3 NEB) via the real AI4Science Studio path campaigns/w-alloy-lux/deployments-lux/launchers/prepare-walloy-lux.sh
#       with AI4S_SCF_PROFILE from campaign.yaml, PREP_LOCAL=1 (node-local pseudo copy, then path rewritten) and the AI4Science Studio
#       config copy (since 2026-12-08 the verb `dft prepare` with the site overlay, matsim-agents pin 052a62a). Goldens: tests/golden/walloy-inputs/{sha256.txt,sidecars.txt,kconv/*,full/*,manifests/*}.
#   (b) numeric, namelist-normalised comparison with the previous validated run's inputs (tools/regress/pwin_compare.py) under
#       /lustre/orion/csc709/scratch/ashwinaji/walloy-run-2026-12-04/{kconv-lux,campaign-inputs}. Not a golden file: a
#       pass/fail. Only pseudo_dir (a path) is ignored; conv_thr is NOT ignored (see EXPECTED DELTA).
#
#   EXPECTED DELTA (2026-12-07, pin 446a375b, re-keyed to d48ea6a5 the same day, to the interim fork pin 966ea41b on 2026-12-08 and to ORNL main 052a62a on 2026-12-14): the validated 2026-12-04 inputs differ from today's generated ones in exactly four keys:
#   ecutwfc 100 -> 180 and ecutrho 1200 -> 2160 (owner decision 2026-12-05, applied 2026-12-07; unvalidated on our side), conv_thr 1e-7 -> 1e-9
#   (Max, 2026-12-06) and electron_maxstep 150 -> 200 (the matsim-agents profile since 446a375b inherits its default 200).
#   tools/regress/expected_delta_s5b.txt declares them KEYED TO THAT PIN. While the checkout is at that pin, (b) passes only if every compared
#   input differs from the validated one in exactly those keys with exactly those values (a missing delta, a different value or any extra
#   difference fails). At any other pin the file is inert, so the delta expires when the pin moves. This is deliberately not an --ignore
#   (that would hide a later change of a value); the only ignored key is pseudo_dir.
#
# IMPORTANT (recorded 2026-12-06, so nobody "fixes" it): byte equality of today's generated inputs to the VALIDATED k4/k6 inputs
# (kconv-lux/k4,k6 of 2026-12-04, run at matsim-agents 501f117) is impossible by construction: matsim-agents writes
# `mixing_beta = 1.00000000d-01` and aligned `mixing_ndim      = 12` where the old sed-edited file had `mixing_beta = 0.1` and
# `   mixing_ndim = 12` (checked 2026-12-06: those two lines, the pseudo_dir path, and conv_thr 1e-7 -> 1e-9 after commit 66d1f75 are
# the ONLY textual differences for k4 and k6). So the validated k4/k6 inputs differ byte-wise only by formatting (plus the
# pseudo path and conv_thr); part (b) shows they are numerically identical.
# Also: the manifest field `input_sha256` hashes pw.in with the random node-local pseudo path, so it changes on every run;
# it is excluded and the sha256 of the final (pseudo_dir-normalised) pw.in is recorded instead.
#
# Needs: MATSIM_PY (python with matsim_agents deps; reused /tmp/walloy-venv on 2026-12-06), MATSIM_AGENTS_REPO (matsim-agents checkout; the
# golden is only valid at the campaign pin; pin_bump_check.sh deliberately points it at a candidate), and the pseudo dir
# (MATSIM_PSEUDO_DIR, default from campaign.yaml). SKIPs (exit 0, clear message) if any is absent; (b) skips if the run dir is absent.
# usage: [MATSIM_PY=.. MATSIM_AGENTS_REPO=.. [MATSIM_PSEUDO_DIR=..]] walloy_inputs_golden.sh [--update] [--root TREE] [--golden-dir D]
set -euo pipefail
# shellcheck source=tools/regress/_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
regress_parse_args walloy-inputs "$@"

skip() { echo "S5 walloy_inputs_golden: SKIP ($*)"; exit 0; }
[ -n "${MATSIM_PY:-}" ] && [ -x "${MATSIM_PY}" ] || skip "MATSIM_PY not set or not executable: needs a python with matsim_agents deps (ase numpy pydantic pyyaml typer)"
[ -n "${MATSIM_AGENTS_REPO:-}" ] && [ -d "${MATSIM_AGENTS_REPO}/src/matsim_agents" ] || skip "MATSIM_AGENTS_REPO not set or not a matsim-agents checkout"
CAMPAIGN_YAML="${REGRESS_ROOT}/campaigns/w-alloy-lux/campaign.yaml"
render() { env -i PATH=/usr/bin:/bin HOME="${HOME:-/nonexistent}" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${REGRESS_ROOT}/tools" \
           "${AI4S_PYTHON}" -W ignore::RuntimeWarning -m ai4s_validate.campaign_render "${CAMPAIGN_YAML}" "$@"; }
PSEUDO="${MATSIM_PSEUDO_DIR:-$(render get inputs.MATSIM_PSEUDO_DIR.default 2>/dev/null || true)}"
if [ -z "${PSEUDO}" ]; then
  PSEUDO="$("${AI4S_PYTHON}" - "${CAMPAIGN_YAML}" <<'PY'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))["inputs"]["MATSIM_PSEUDO_DIR"]["default"])
PY
)"
fi
[ -d "${PSEUDO}" ] || skip "pseudo directory not found: ${PSEUDO} (set MATSIM_PSEUDO_DIR)"
PROFILE="$("${AI4S_PYTHON}" - "${CAMPAIGN_YAML}" <<'PY'
import sys, yaml
print((yaml.safe_load(open(sys.argv[1]))["engine"].get("scf_profile") or ""))
PY
)"
# matsim_agents must be imported from MATSIM_AGENTS_REPO/src, not from a different editable install in MATSIM_PY's venv
where="$(env -i PATH=/usr/bin:/bin PYTHONPATH="${MATSIM_AGENTS_REPO}/src" "${MATSIM_PY}" -c 'import matsim_agents; print(matsim_agents.__file__)' 2>&1 || true)"
case "${where}" in "${MATSIM_AGENTS_REPO}"/src/*) ;; *) skip "MATSIM_PY cannot import matsim_agents from ${MATSIM_AGENTS_REPO}/src (got: ${where})" ;; esac

PREP="${REGRESS_ROOT}/campaigns/w-alloy-lux/deployments-lux/launchers/prepare-walloy-lux.sh"
GEN="${SCRATCH}/gen"; mkdir -p "${GEN}" "${SCRATCH}/out/manifests" "${SCRATCH}/out/kconv" "${SCRATCH}/out/full"
gen_env=(env -i PATH=/usr/bin:/bin HOME="${HOME:-/nonexistent}" LANG=C LC_ALL=C TMPDIR="${SCRATCH}" PYTHONDONTWRITEBYTECODE=1
         MATSIM_PY="${MATSIM_PY}" MATSIM_AGENTS_REPO="${MATSIM_AGENTS_REPO}" MATSIM_PSEUDO_DIR="${PSEUDO}"
         AI4S_SCF_PROFILE="${PROFILE}" PREP_LOCAL=1 AI4S_PYTHON="${AI4S_PYTHON}")
for mode in kconv full; do
  "${gen_env[@]}" "${PREP}" "${mode}" "${GEN}/${mode}" > "${SCRATCH}/gen-${mode}.log" 2>&1 \
    || { echo "S5: prepare-walloy-lux.sh ${mode} failed:" >&2; tail -20 "${SCRATCH}/gen-${mode}.log" >&2; exit 1; }
  mkdir -p "${GEN}/${mode}_x"; tar -xzf "${GEN}/${mode}.tgz" -C "${GEN}/${mode}_x" --strip-components=1
done

OUT="${SCRATCH}/out"
{
  sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'
  echo; echo "Generated at matsim-agents $(git -C "${MATSIM_AGENTS_REPO}" rev-parse HEAD 2>/dev/null || echo unknown) (the golden is only valid at the campaign pin)"
  echo "scf_profile: ${PROFILE:-<matsim-agents default>}"
} > "${OUT}/HEADER.txt"
sha() { sed "s#${PSEUDO}#<PSEUDO_DIR>#g" "$1" | sha256sum | cut -d' ' -f1; }   # pw.in embeds the pseudo dir: normalise before hashing
{
  for f in "${GEN}"/kconv_x/k*/pw.in "${GEN}"/full_x/*/pw.in; do echo "$(sha "$f")  ${f#"${GEN}"/}"; done
  for f in "${GEN}"/full_x/*/structure.extxyz "${GEN}"/full_x/*/initial.extxyz "${GEN}"/full_x/*/final.extxyz; do
    [ -f "$f" ] && echo "$(sha256sum "$f" | cut -d' ' -f1)  ${f#"${GEN}"/}"
  done
} | sed -e 's#  kconv_x/#  kconv/#' -e 's#  full_x/#  full/#' | LC_ALL=C sort -k2 > "${OUT}/sha256.txt"
for f in "${GEN}"/kconv_x/k*/pw.in; do k="$(basename "$(dirname "$f")")"; "${AI4S_PYTHON}" "${REGRESS_HOME_TREE}/tools/regress/pwin_compare.py" --header "$f" > "${OUT}/kconv/${k}.header.txt"; done
for f in "${GEN}"/full_x/*/pw.in; do c="$(basename "$(dirname "$f")")"; "${AI4S_PYTHON}" "${REGRESS_HOME_TREE}/tools/regress/pwin_compare.py" --header "$f" | sed "s#${PSEUDO}#<PSEUDO_DIR>#g" > "${OUT}/full/${c}.header.txt"; done
# sidecars the matsim-agents verb adds next to the inputs (names only: their content carries the engine commit and paths)
{ (cd "${GEN}" && find kconv_x full_x \( -name workload.json -o -name prepared_manifest.json \) -print) | sed -e 's#^kconv_x/#kconv/#' -e 's#^full_x/#full/#' | LC_ALL=C sort; } > "${OUT}/sidecars.txt"
sed -e "s#${PSEUDO}#<PSEUDO_DIR>#g" "${GEN}/kconv_x/manifest.json" > "${OUT}/manifests/kconv-manifest.json"
"${AI4S_PYTHON}" "${REGRESS_HOME_TREE}/tools/regress/normalise_manifest.py" "${GEN}/full_x/campaign_manifest.json" > "${OUT}/manifests/campaign-manifest.normalised.json"

rc=0
regress_finish "S5a walloy_inputs_golden ($(wc -l < "${OUT}/sha256.txt") hashed files; matsim-agents $(git -C "${MATSIM_AGENTS_REPO}" rev-parse --short HEAD 2>/dev/null))" || rc=1

# (b) numeric comparison with the previous validated inputs
OLD="${WALLOY_PREVIOUS_RUN:-/lustre/orion/csc709/scratch/ashwinaji/walloy-run-2026-12-04}"
if [ -d "${OLD}/kconv-lux" ] && [ -d "${OLD}/campaign-inputs" ]; then
  if "${AI4S_PYTHON}" "${REGRESS_HOME_TREE}/tools/regress/pwin_compare.py" --against-previous "${OLD}" "${GEN}/kconv_x" "${GEN}/full_x" \
       --expected-delta-file "${REGRESS_HOME_TREE}/tools/regress/expected_delta_s5b.txt" --pin "$(git -C "${MATSIM_AGENTS_REPO}" rev-parse HEAD)" > "${SCRATCH}/prev.txt" 2>&1; then
    echo "S5b numeric compare with previous validated inputs: OK ($(tail -n 1 "${SCRATCH}/prev.txt"))"
  else
    echo "S5b numeric compare with previous validated inputs: FAIL (differences below; at a pin bump this is where electron_maxstep etc. show)" >&2
    grep -v '^OK ' "${SCRATCH}/prev.txt" | head -${REGRESS_DIFF_LINES:-60} >&2; rc=1
  fi
else
  echo "S5b numeric compare: SKIP (previous run directory not readable: ${OLD})"
fi
exit "${rc}"
