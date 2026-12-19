#!/usr/bin/env python3
"""Shrink the COPIED campaign configs for the mock campaign test (never the production ones).

    mock_overlay.py WORK_CAMPAIGN_DIR OUTPUT_DIR

CPU instead of CUDA, a 54-site defect catalog with one solute, four-image NEBs with a step cap, a 16-site alloy
cell. The values are chosen for speed, not for physics: results of the mock run are plumbing evidence only."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

work, out = Path(sys.argv[1]), Path(sys.argv[2])
cfg = work / "config"

for f in cfg.glob("*.yaml"):
    text = f.read_text()
    if "device: cuda" in text:
        f.write_text(text.replace("device: cuda", "device: cpu"))

# Defect catalog: 3x3x3 bcc (54 sites), vacancy and divacancy (first shell), one solute-vacancy complex.
p = cfg / "defect-catalog-lux.yaml"
c = yaml.safe_load(p.read_text())
c["catalog"] = {
    "host": c["catalog"]["host"],
    "lattice_parameter_A": c["catalog"]["lattice_parameter_A"],
    "supercell": 3,
    "solutes": ["Ta"],
    "vacancy_clusters": {"max_size": 2, "max_shell": 1},
    "solute_vacancy": {},
}
c["relax"].update({"fmax_eV_per_A": 0.02, "max_steps": 400})
c["relax"].pop("gas_references", None)
p.write_text(yaml.safe_dump(c, sort_keys=False))

# NEB template (not valid YAML before rendering: @@ placeholders), so a text edit.
p = cfg / "defect-neb-mlip-lux.yaml"
t = p.read_text()
t = re.sub(r"^neb:.*$", "neb: {n_images: 4, interpolation: idpp, climbing_image: false, fmax_eV_per_A: 0.1, max_steps: 60, endpoint_fmax_eV_per_A: 0.02, endpoint_max_steps: 300, endpoint_force_growth_threshold: null}", t, flags=re.M)
p.write_text(t)

# Alloy cell for alloy_elastic: 2x2x2 bcc = 16 sites with integer counts of the six species.
p = cfg / "alloy-sro-six-element-lux.yaml"
a = yaml.safe_load(p.read_text())
a["mc_supercell"] = [2, 2, 2]
a["mc_composition"] = [0.5, 0.125, 0.125, 0.125, 0.0625, 0.0625]
p.write_text(yaml.safe_dump(a, sort_keys=False))
# Cascade template: the production 8x8x8 cell stays (the PKA must sit in the central region of a large enough cell and the
# spectrum composition must match the cell exactly); only the ensemble is cut to the engine minimum of two realisations.
p = cfg / "cascade-mlip-lux.yaml"
t = p.read_text()
t = re.sub(r"ensemble: \{.*\}", "ensemble: {initial_realizations: 2, max_realizations: 2, relative_ci_half_width: 0.3}", t)
p.write_text(t)

# The model gate: the COPIED _common.sh only gets an integration-test escape hatch. It qualifies nothing, writes no
# record, marks the output directory, and refuses any OUTPUT_DIR that does not contain "integration-test".
p = work / "stages" / "_common.sh"
t = p.read_text()
anchor = '  [[ "${RUN:-0}" == 1 || "${DISPATCH:-0}" == 1 ]] || return 0\n'
assert t.count(anchor) == 1
hatch = anchor + """  if [[ "${MATSIM_UNQUALIFIED_INTEGRATION_TEST:-0}" == 1 ]]; then
    case "${OUTPUT_DIR}" in *integration-test*) ;; *) echo "FAIL: integration-test mode needs an OUTPUT_DIR containing 'integration-test'" >&2; exit 8 ;; esac
    echo "WARNING: model gate not applied (integration test): the model is NOT qualified; outputs are not science." >&2
    mkdir -p "${OUTPUT_DIR}"; date -u +"%FT%TZ ${BASH_SOURCE[1]##*/}" >> "${OUTPUT_DIR}/UNQUALIFIED-INTEGRATION-TEST"
    return 0
  fi
"""
p.write_text(t.replace(anchor, hatch))
print(f"mock overlay applied to {work}")
