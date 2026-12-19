#!/usr/bin/env bash
# Stage cascades (stage 6): PKA spectrum -> MLIP cascade ensemble. EXPLORATORY (unqualified MLIP, NVE drift). Preview only here:
# renders the config and runs `matsim-agents run` (no dispatch). Launching the ensemble is `resume --dispatch` after approval.
# Exit 3: pka_spectra output missing. Exit 4: HydraGNN weights not configured (model identity needs the files).
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
require_qualified_model
mkdir -p "${OUTPUT_DIR}/logs" "${OUTPUT_DIR}/cascades"
# The cascade-ready file by name: a glob would pick pka-spectrum-full.json (a bare PKASpectrum, sorts first).
# Engines with `kinetics write-yields` (engine #150, in the pin) accept zero-rate
# emitted entries: sample the labelled spectrum (reaction_products, pka-spectrum-cascade.json), whose yields
# kinetics_sources turns into build-sources input. Older engines: the elastic pka-spectrum.json (no per-bin yields).
if matsim_agents kinetics write-yields --help >/dev/null 2>&1; then
  SPEC_DEFAULT="${OUTPUT_DIR}/radiation/pka-spectrum-cascade.json"
else
  SPEC_DEFAULT="${OUTPUT_DIR}/radiation/pka-spectrum.json"
fi
SPEC="${CASCADE_SPECTRUM_FILE:-${SPEC_DEFAULT}}"
if [[ -z "${SPEC}" || ! -f "${SPEC}" ]]; then echo "FAIL: no PKA spectrum file (set CASCADE_SPECTRUM_FILE or run pka_spectra)"; exit 3; fi
: "${MATSIM_HYDRAGNN_LOGDIR:?}" "${MATSIM_HYDRAGNN_CHECKPOINT:?}" || exit 4
[[ -d "${MATSIM_HYDRAGNN_LOGDIR}" ]] || { echo "FAIL: MATSIM_HYDRAGNN_LOGDIR missing"; exit 4; }
CFG="${OUTPUT_DIR}/cascades/cascade.yaml"
export STAGE_DIR OUT="${CFG}"
A="${LATTICE_A:-}"
if [[ -z "${A}" && -f "${OUTPUT_DIR}/host/W/equilibrium.json" ]]; then
    A="$("${MATSIM_PY}" -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["lattice_parameter_A"])' "${OUTPUT_DIR}/host/W/equilibrium.json")"
fi
A="${A:-3.17}" SPEC="${SPEC}" "${MATSIM_PY}" -c '
import json, os, pathlib
lg, ck = os.environ["MATSIM_HYDRAGNN_LOGDIR"], os.environ["MATSIM_HYDRAGNN_CHECKPOINT"]
t = pathlib.Path(os.environ["STAGE_DIR"], "..", "config", "cascade-mlip-lux.yaml").read_text()
# The engine requires the cell to have exactly the spectrum composition, which is the branch composition.
frac = json.loads(pathlib.Path(os.environ["SPEC"]).read_text())["spectrum"]["scenario"]["composition"]
sites = 2 * 8 ** 3
composition = {el: round(f * sites) for el, f in frac.items()}
off = {el: f for el, f in frac.items() if abs(f * sites - composition[el]) > 1e-6}
if off or sum(composition.values()) != sites:
    raise SystemExit(f"FAIL: spectrum composition {frac} is not whole sites on the {sites}-site cascade cell: {off}")
for k, v in {"LATTICE_A": os.environ["A"], "SPECTRUM_FILE": json.dumps(os.environ["SPEC"]), "MODEL_IDENTITY": json.dumps("pending"),
                         "COUNTS": json.dumps(composition), "LOGDIR": json.dumps(lg), "CHECKPOINT": json.dumps(ck)}.items():
    t = t.replace(f"@@{k}@@", v)
pathlib.Path(os.environ["OUT"]).write_text(t)'
# The campaign model (newhead, spin, magnetic moments) as qualified, then its identity from that exact block.
use_campaign_model --pattern random_signs "${CFG}" potential.mlip W Ta Cr V Hf Mo   # Cr: seeded DLM (owner, 2026-12-06)
SPEC="${SPEC}" "${MATSIM_PY}" -c '
import os, pathlib, yaml
from matsim_agents.backends.mlip.config import HydraGNNConfig
p = pathlib.Path(os.environ["OUT"]); c = yaml.safe_load(p.read_text())
c["potential"]["checkpoint"] = HydraGNNConfig(**c["potential"]["mlip"]).model_identifier()
# Per-bin defect yields in report.json (cascade_sources) for kinetics_sources, once the campaign has set the block.
src = yaml.safe_load(pathlib.Path(os.environ["STAGE_DIR"], "..", "config", "kinetics-sources-lux.yaml").read_text())["cascade_sources"]
unset = [k for k, v in src.items() if v is None]
if unset:
    print(f"NOTE: config/kinetics-sources-lux.yaml [cascade_sources] unset {unset}: the cascades will report no yields")
else:
    # The engine (source_terms.py build_cascade_sources) refuses an unlabelled spectrum with several isotope entries
    # for one element, and only when the report is assembled, after the whole ensemble ran: refuse here instead.
    import collections, json, sys
    spec = json.loads(pathlib.Path(os.environ["SPEC"]).read_text())["spectrum"]["spectra"]
    if all(e.get("product_kind") is None for e in spec):
        rep = {el: n for el, n in collections.Counter(e["species"]["element"] for e in spec).items() if n > 1}
        if rep:
            print("BLOCKED (exit 5): cascade_sources is set but " + os.environ["SPEC"] + " is unlabelled with several "
                  f"isotope entries per element {dict(sorted(rep.items()))}; the engine cannot build per-bin yields from "
                  "it (it would fail after the ensemble). Needs the labelled radiation/pka-spectrum-cascade.json "
                  "(reaction_products), which needs an engine with `kinetics write-yields`; or unset [cascade_sources] "
                  "to run cascades without yields.")
            sys.exit(5)
    c["cascade_sources"] = src
p.write_text(yaml.safe_dump(c, sort_keys=False))' || exit $?
run_args=(--runs-dir "${OUTPUT_DIR}/cascades")
if [[ "${RUN:-0}" == 1 ]]; then
    run_args+=(--dispatch)
fi
# Re-running the stage (after a wall-time end) resumes the existing run: finished cascades are not redone.
mapfile -t records < <(find "${OUTPUT_DIR}/cascades" -mindepth 2 -maxdepth 2 -name run-record.json 2>/dev/null | sort)
if [[ "${RUN:-0}" == 1 && ${#records[@]} -eq 1 ]]; then
  matsim_agents resume "$(dirname "${records[0]}")" --dispatch 2>&1 | tee -a "${OUTPUT_DIR}/logs/cascades.log"
elif [[ ${#records[@]} -gt 1 ]]; then
  echo "FAIL: several cascade runs under ${OUTPUT_DIR}/cascades: ${records[*]}" >&2; exit 2
else
  matsim_agents run "${CFG}" "${run_args[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/cascades.log"
fi
if [[ "${RUN:-0}" == 1 ]]; then
    mapfile -t reports < <(find "${OUTPUT_DIR}/cascades" -path '*/cascade/report.json' -type f | sort)
    [[ ${#reports[@]} -eq 1 ]] || {
        echo "FAIL: dispatched cascade run wrote ${#reports[@]} reports under ${OUTPUT_DIR}/cascades; expected one" >&2
        exit 3
    }
    echo "cascades complete (exploratory): ${reports[0]}"
else
    echo "cascades preview (exploratory): ${CFG}; set RUN=1 to dispatch"
fi
# Provenance next to the cascade config: what was used, and what is NOT validated.
SPEC="${SPEC}" CFG="${CFG}" OUT_DIR="${OUTPUT_DIR}" ENGINE="$(git -C "${MATSIM_AGENTS_REPO}" rev-parse HEAD)" "${MATSIM_PY}" -I -c '
import hashlib, json, os, pathlib
spec = pathlib.Path(os.environ["SPEC"]); cfg = pathlib.Path(os.environ["CFG"])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
rec = pathlib.Path(os.environ["OUT_DIR"], "mlip-qualification", "model-qualification.json")
identity = ""
try:
    identity = json.loads(spec.read_text()).get("identity", "")
except Exception:
    pass
out = {"engine_commit": os.environ["ENGINE"], "spectrum_file": str(spec), "spectrum_sha256": sha(spec),
       "spectrum_identity": identity, "spectrum_unvalidated": "unvalidated" in identity.lower() or not identity,
       "cascade_config_sha256": sha(cfg),
       "model_sha256": json.loads(rec.read_text()).get("model_sha256") if rec.is_file() else None}
pathlib.Path(os.environ["OUT_DIR"], "cascades", "provenance.json").write_text(json.dumps(out, indent=2) + "\n")
if out["spectrum_unvalidated"]:
    print("WARNING: the PKA spectrum is illustrative/unvalidated; cascade statistics are not design-basis")
'
