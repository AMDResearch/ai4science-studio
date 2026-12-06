#!/usr/bin/env bash
# Stage alloy_elastic: zero-temperature elastic constants (c11, c12, c44) of the six-element random alloy, engine
# scripts/diagnostics/alloy_elastic.py (compute_elastic_tensor, relaxed ions) on 1,024-site cells, one per seed.
# Feeds the creep mechanism of material_classification (c44); nothing else. EXPLORATORY: random arrangements (no
# short-range order), 0 K, carries the MLIP error. Composition and cell: config/alloy-sro-six-element-lux.yaml
# (species, mc_composition, mc_supercell). Lattice: LATTICE_A, else the W a0 of host_properties, else that config.
# Default = plan (prints the command). RUN=1 evaluates the MLIP on 1,024 atoms (CPU is enough, a GPU is faster; run it
# on a compute node, not the login node; needs approval):
# one cell relaxation and a strained, ion-relaxed evaluation per strain and amplitude, per seed. Seeds: ALLOY_ELASTIC_SEEDS (default "0 1 2").
# Output: ${OUTPUT_DIR}/alloy-elastic/alloy-elastic.json. Exit 6: the engine lacks the script; 1: not converged.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
require_qualified_model
S=scripts/diagnostics/alloy_elastic.py
[[ -f "${S}" ]] || { echo "BLOCKED (exit 6): engine checkout has no ${S}; the pin must include it"; exit 6; }
CONF="${STAGE_DIR}/../config/alloy-sro-six-element-lux.yaml"
DEST="${OUTPUT_DIR}/alloy-elastic"; mkdir -p "${DEST}" "${OUTPUT_DIR}/logs"
if [[ -z "${LATTICE_A:-}" && -f "${OUTPUT_DIR}/host/W/equilibrium.json" ]]; then
  LATTICE_A="$("${MATSIM_PY}" -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["lattice_parameter_A"])' "${OUTPUT_DIR}/host/W/equilibrium.json")"
fi
# Integer site counts of the mc_composition on the mc_supercell (bcc: 2 sites per cubic cell); refuse a non-integer count.
read -r CELLS COUNTS A0 < <("${MATSIM_PY}" -I -c 'import sys,yaml
c=yaml.safe_load(open(sys.argv[1])); n=c["mc_supercell"]
assert len(set(n))==1, "alloy_elastic needs a cubic mc_supercell"
sites=2*n[0]**3; out=[]
for s,x in zip(c["species"], c["mc_composition"]):
    k=round(x*sites)
    assert abs(k-x*sites)<1e-6, f"{s}: {x*sites} is not an integer site count"
    out.append(f"{s}:{k}")
print(n[0], ",".join(out), c["lattice_parameter_A"])' "${CONF}")
cmd=("${MATSIM_PY}" "${S}" --mlip-config "${DEST}/mlip.yaml" --lattice bcc --a "${LATTICE_A:-${A0}}" --cells "${CELLS}"
  --counts "${COUNTS}" --seeds ${ALLOY_ELASTIC_SEEDS:-0 1 2} --out "${DEST}/alloy-elastic.json")
if [[ "${RUN:-0}" != 1 ]]; then echo "plan (RUN=1 to execute on a compute node; needs approval; CPU is enough):"; printf '  %q' "${cmd[@]}"; echo; exit 0; fi
cp "${OUTPUT_DIR}/mlip-qualification/mlip-eval.yaml" "${DEST}/mlip.yaml"
use_campaign_model --pattern random_signs "${DEST}/mlip.yaml" mlip W Ta Cr V Hf Mo   # Cr: seeded DLM, as alloy_sro_mc
"${cmd[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/alloy-elastic.log"
