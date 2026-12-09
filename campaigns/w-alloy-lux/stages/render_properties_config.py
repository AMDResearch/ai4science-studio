#!/usr/bin/env python3
"""Render an engine materials-properties YAML from the engine's pinned W example (no physics edits beyond
element, starting lattice, and stage on/off). Usage:
  render_properties_config.py host ELEMENT OUT.yaml     # all defect stages, alloy off
  render_properties_config.py alloy OUT.yaml            # six-species pair-model MC only
Env: MATSIM_AGENTS_REPO, OUTPUT_DIR (substituted by the engine's ${OUTPUT_DIR})."""
import copy, sys, pathlib, os, yaml

here = pathlib.Path(__file__).resolve().parent
cfg_dir = here.parent / "config"
base = yaml.safe_load((pathlib.Path(os.environ["MATSIM_AGENTS_REPO"]) / "examples/materials_properties/w_bcc_hydragnn.yaml").read_text())
mode = sys.argv[1]
c = copy.deepcopy(base)
if mode == "host":
    el, out = sys.argv[2], sys.argv[3]
    tab = yaml.safe_load((cfg_dir / "host-properties-lux.yaml").read_text())["elements"][el]
    c["vars"].update(ELEMENT=el, ALLOY_PARTNER=tab["alloy_partner"], OUTPUT_DIR=f"host-{el}")
    c["material"]["lattice_parameter_A"] = tab["lattice_parameter_A"]
    c["alloy"]["enabled"] = False          # six-element alloy handled by alloy_sro_mc
elif mode == "alloy":
    out = sys.argv[2]
    a = yaml.safe_load(pathlib.Path(os.environ.get("ALLOY_CONFIG", cfg_dir / "alloy-sro-six-element-lux.yaml")).read_text())
    c["vars"].update(ELEMENT="W", OUTPUT_DIR="alloy-sro")
    c["material"]["lattice_parameter_A"] = float(os.environ.get("LATTICE_A", a["lattice_parameter_A"]))
    c["phonons"]["enabled"] = False
    c["surfaces"]["enabled"] = False
    c["stacking_faults"] = []
    c["grain_boundaries"] = []
    c["diffusion"]["enabled"] = False
    c["alloy"].update({k: v for k, v in a.items() if k not in ("lattice_parameter_A")})
    c["alloy"]["enabled"] = True
else:
    sys.exit(f"unknown mode {mode}")
# The engine resolves ${OUTPUT_DIR} from the process env first (execution/variables.py), so pin the absolute path here.
c["output_dir"] = os.environ["OUTPUT_DIR"]
pathlib.Path(out).write_text(yaml.safe_dump(c, sort_keys=False))
