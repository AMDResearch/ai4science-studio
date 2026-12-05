#!/bin/bash
# Read-only readiness report for the W-alloy campaign on Lux. Safe on a login node: it loads no job,
# runs no pw.x and submits nothing. It only inspects modules, files and Slurm metadata.
# usage: [PW_BIN=...] [MATSIM_PSEUDO_DIR=...] [MATSIM_PY=...] [ACCOUNT=...] check-lux-readiness.sh
set -uo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LUX_DIR="$(CDPATH= cd -P -- "${SCRIPT_DIR}/.." && pwd -P)"   # Studio: campaigns/w-alloy-lux/deployments-lux
PROJECT_ROOT="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout at the campaign pin)}}"
bad=0
say() { printf '%-34s %s\n' "$1" "$2"; }
ok() { say "$1" "OK  $2"; }
no() { say "$1" "MISSING  $2"; bad=1; }

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/lux-qe-env.sh"
if lux_load_qe_modules 2>/dev/null; then ok "Lux QE launcher" "${LUX_QE_LAUNCHER}"; else no "Lux QE launcher" "set PROJECT_ROOT to the matsim-agents checkout at the pin"; fi
if lux_resolve_pw_bin 2>/dev/null; then ok "pw.x" "${PW_BIN}"; else no "pw.x" "build with deployments/lux/setup/build-qe-gpu-lux.sh or set PW_BIN"; fi

if [[ -n "${MATSIM_PSEUDO_DIR:-}" && -d "${MATSIM_PSEUDO_DIR}" ]]; then
  miss=0
  for f in W.pbe-spn-kjpaw_psl.1.0.0.UPF Ta.pbe-spn-kjpaw_psl.1.0.0.UPF Cr.pbe-spn-kjpaw_psl.1.0.0.UPF \
           V.pbe-spnl-kjpaw_psl.1.0.0.UPF Hf.pbe-spn-kjpaw_psl.1.0.0.UPF Mo.pbe-spn-kjpaw_psl.1.0.0.UPF; do
    [[ -s "${MATSIM_PSEUDO_DIR}/${f}" ]] || { echo "  missing ${f}"; miss=1; }
  done
  (( miss )) && no "pseudopotentials (6 alloy)" "stage with setup/stage-pseudopotentials-lux.sh" || ok "pseudopotentials (6 alloy)" "${MATSIM_PSEUDO_DIR}"
  [[ -f "${MATSIM_PSEUDO_DIR}/SHA256SUMS" ]] && ( cd "${MATSIM_PSEUDO_DIR}" && sha256sum -c --quiet SHA256SUMS ) && ok "pseudopotential sha256" "SHA256SUMS verifies" || no "pseudopotential sha256" "SHA256SUMS absent or mismatching"
else
  no "MATSIM_PSEUDO_DIR" "unset or not a directory"
fi

[[ -n "${MATSIM_PY:-}" && -x "${MATSIM_PY}" ]] && ok "MATSIM_PY" "${MATSIM_PY}" || no "MATSIM_PY" "python with matsim_agents deps (ase, numpy, pydantic, pyyaml)"
if command -v sinfo >/dev/null; then
  echo "--- partitions (verify names/limits; do not assume) ---"; sinfo -o '%P %a %l %D %G' 2>&1 | head
  echo "--- QoS ---"; sacctmgr -n -P show qos format=Name,MaxWall,MaxTRESPU,MaxJobsPU 2>&1 | head
  echo "--- associations for ${USER:-me} ---"; sacctmgr -n -P show assoc user="${USER:-}" format=Account,Partition,QOS 2>&1 | head
fi
echo "--- job-script rules ---"
if grep -rnE --exclude=check-lux-readiness.sh '^#SBATCH -A|^#SBATCH -[oe] +/|/lustre''/orion/' "${LUX_DIR}" >/dev/null 2>&1; then
  no "deployments-lux rules" "found -A, absolute -o/-e, or /lustre/orion literal"
else ok "deployments-lux rules" "no -A, no absolute log paths, no site paths"; fi
exit "${bad}"
