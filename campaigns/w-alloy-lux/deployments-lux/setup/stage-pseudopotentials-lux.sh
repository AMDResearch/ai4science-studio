#!/bin/bash
# Stage the pslibrary 1.0.0 PBE PAW UPFs the W-alloy campaign needs into a Lux project-space directory.
# Run on a LOGIN node (compute nodes have no internet). Downloads only files that are missing; never overwrites.
# usage: MATSIM_PSEUDO_DIR=<target dir on the Lux project space> [MATSIM_PY=<python with pyyaml>] stage-pseudopotentials-lux.sh
# The login-node proxy resets large downloads often (Cr and H needed many attempts), so each file is retried.
# After downloading it writes SHA256SUMS and SOURCE.txt and verifies every file against the checked-in manifest
# deployments/common/pseudopotentials/pslibrary-1.0.0-pbe-paw.yaml (no access to the Frontier copy is needed).
# Stage into a directory that is local or fast: tens of small writes on a degraded Lustre can take minutes.
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
LUX_DIR="$(CDPATH= cd -P -- "${SCRIPT_DIR}/.." && pwd -P)"   # Studio: campaigns/w-alloy-lux/deployments-lux
PROJECT_ROOT="${PROJECT_ROOT:-${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO (engine checkout at the campaign pin)}}"
MANIFEST="${PROJECT_ROOT}/deployments/common/pseudopotentials/pslibrary-1.0.0-pbe-paw.yaml"
DEST="${MATSIM_PSEUDO_DIR:?set MATSIM_PSEUDO_DIR}"
BASE="${PSEUDO_BASE_URL:-https://pseudopotentials.quantum-espresso.org/upf_files}"
TRIES="${PSEUDO_TRIES:-8}"
FILES=(
  W.pbe-spn-kjpaw_psl.1.0.0.UPF Ta.pbe-spn-kjpaw_psl.1.0.0.UPF Cr.pbe-spn-kjpaw_psl.1.0.0.UPF
  V.pbe-spnl-kjpaw_psl.1.0.0.UPF Hf.pbe-spn-kjpaw_psl.1.0.0.UPF Mo.pbe-spn-kjpaw_psl.1.0.0.UPF
  Re.pbe-spn-kjpaw_psl.1.0.0.UPF Os.pbe-spn-kjpaw_psl.1.0.0.UPF Ti.pbe-spn-kjpaw_psl.1.0.0.UPF
  H.pbe-kjpaw_psl.1.0.0.UPF He.pbe-kjpaw_psl.1.0.0.UPF
)
mkdir -p "${DEST}"
cd "${DEST}"
for f in "${FILES[@]}"; do
  if [[ -s "${f}" ]]; then echo "have ${f}"; continue; fi
  ok=0
  for ((i = 1; i <= TRIES; i++)); do
    rm -f "${f}.part"
    if curl -sfS --max-time 300 -o "${f}.part" "${BASE}/${f}"; then mv "${f}.part" "${f}"; ok=1; break; fi
    sleep 3
  done
  [[ "${ok}" == 1 ]] || { echo "FAILED ${f} after ${TRIES} tries" >&2; exit 1; }
  echo "fetched ${f}"
done
sha256sum "${FILES[@]}" > SHA256SUMS
printf 'pslibrary 1.0.0 PBE PAW from %s\nstaged %s on %s\n' "${BASE}" "$(date -u +%FT%TZ)" "$(hostname)" > SOURCE.txt
PY="${MATSIM_PY:-python3}"
"${PY}" - "${MANIFEST}" <<'PYEOF'
import hashlib, sys
import yaml
m = yaml.safe_load(open(sys.argv[1]))
bad = 0
for el, e in m["pseudopotentials"].items():
    h = hashlib.sha256(open(e["filename"], "rb").read()).hexdigest()
    ok = h == e["sha256"]
    bad += not ok
    print(f"{el:3s} {e['filename']} {'MATCH' if ok else 'MISMATCH'}")
sys.exit(1 if bad else 0)
PYEOF
echo "staged and verified in ${DEST}"
