#!/usr/bin/env python3
"""Put the campaign's one MLIP model into a rendered engine config, in place.

    apply_mlip_model.py FILE KEY.PATH [--elements W Ta Cr ...] [--moment-pattern P] [--describe]

KEY.PATH is the dotted location of the ``mlip`` block in FILE (``mlip``, ``relax.mlip``,
``potential.mlip``). Every MLIP stage calls this on its rendered config, so all of them run the same
model the same way, the model that mlip_qualification qualified.

The model comes from the environment (stages/_common.sh documents the variables):
  MATSIM_HYDRAGNN_LOGDIR, MATSIM_HYDRAGNN_CHECKPOINT  the model files (unchanged meaning)
  MATSIM_HYDRAGNN_NEWHEAD   newhead.json of a finetune_hydragnn_newhead model, when it is not
                            <logdir>/newhead.json (engine #101/#102/#144)
  MATSIM_MLIP_MAGNETIC_MOMENTS  per-element collinear moments in muB for a model with moment inputs,
                            e.g. "Cr=0.9". These are used for structures with no per-site initial_magmoms.
                            There is no default: the value is physics and needs a DFT source.
  MATSIM_FT_DATA            a finetune_training_set.py output (stages/finetune.sh). When the variable
                            above is unset, the moments are read from its eval-crystals.txt: the
                            fm=/afm= moment of each element's DFT reference state.
  MATSIM_MLIP_DLM_SEED      seed of --moment-pattern random_signs (default 7, the campaign seed).

--moment-pattern (the stage's magnetic state, owner decision 2026-12-06): the per-site signs the engine
puts on the per-element moments (HydraGNNConfig.moment_pattern). Without it every site of an element
gets the same sign, i.e. ferromagnetic Cr, where Cr's moment collapses.
  afm_sublattice  alternating nearest-neighbour sublattices (host_properties); the engine refuses a
                  Cr structure without two sublattices (one-site cell, interstitial, boundary).
  random_signs    seeded disordered local moments, fixed per atom index (alloy_sro_mc, cascades,
                  defect_neb_mlip).
It applies only to a model with moment inputs, and needs an engine with moment_pattern: exit 6 otherwise.

Rules, all from the engine at the pin (backends/mlip/config.py HydraGNNConfig):
- Pretrained branch-7 (no newhead.json): the block keeps the campaign's spin conditioning (1.0).
- Fine-tuned head (newhead.json): ``spin``/``charge`` are removed. The engine adopts the values
  recorded in newhead.json, and an explicit conflicting value is refused.
- A head with moment inputs (newhead.json magnetic_features): ``magnetic_moments`` is set from
  MATSIM_MLIP_MAGNETIC_MOMENTS. When ``--elements`` holds one of the model's magnetizable elements and
  no moment is given, this exits 9 before any GPU time is spent; the engine would refuse the structure.
With MATSIM_HYDRAGNN_LOGDIR unset (plan mode), the file is left untouched and exit is 0.
--describe prints one JSON line (newhead, magnetic, magnetizable elements) and changes nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

LEGACY_SPIN = 1.0  # the campaign's conditioning for the pretrained branch-7 (BEST6) model


def model_facts() -> dict:
    logdir = os.environ.get("MATSIM_HYDRAGNN_LOGDIR", "")
    if not logdir or not Path(logdir).is_dir():
        return {"resolved": False}
    explicit = os.environ.get("MATSIM_HYDRAGNN_NEWHEAD") or None
    newhead = Path(explicit) if explicit else Path(logdir) / "newhead.json"
    if explicit and not newhead.is_file():
        sys.exit(f"MATSIM_HYDRAGNN_NEWHEAD={explicit} does not exist")
    facts = {"resolved": True, "logdir": logdir, "newhead": str(newhead) if newhead.is_file() else None,
             "explicit_newhead": bool(explicit), "magnetic": False, "magnetizable_elements": []}
    if facts["newhead"]:
        from matsim_agents.backends.mlip.hydragnn_newhead import newhead_magnetic

        spec = newhead_magnetic(json.loads(newhead.read_text()))
        if spec is not None:
            facts.update(magnetic=True, magnetizable_elements=list(spec["magnetizable_elements"]))
    return facts


def moments_from_ft_data() -> dict[str, float] | None:
    """Per-element moments of the training set's DFT reference states (eval-crystals.txt)."""
    data = os.environ.get("MATSIM_FT_DATA", "")
    path = Path(data) / "eval-crystals.txt" if data else None
    if path is None:
        return None
    if not path.is_file():
        sys.exit(f"MATSIM_FT_DATA={data} has no eval-crystals.txt")
    out = {}
    for line in path.read_text().splitlines():
        fields = line.strip().split(":")
        if len(fields) >= 4 and fields[-1].partition("=")[0] in ("fm", "afm"):
            out[fields[0]] = float(fields[-1].partition("=")[2])
    return out or None


def moments_from_env() -> dict[str, float] | None:
    raw = os.environ.get("MATSIM_MLIP_MAGNETIC_MOMENTS", "").strip()
    if not raw:
        return moments_from_ft_data()
    out = {}
    for item in raw.replace(";", ",").split(","):
        el, sep, val = item.strip().partition("=")
        if not sep:
            sys.exit(f"MATSIM_MLIP_MAGNETIC_MOMENTS: expected EL=muB items, got {item!r}")
        out[el.strip()] = float(val)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("file", type=Path, nargs="?")
    ap.add_argument("key", nargs="?")
    ap.add_argument("--elements", nargs="*", default=[])
    ap.add_argument("--moment-pattern", choices=("afm_sublattice", "random_signs"))
    ap.add_argument("--describe", action="store_true")
    a = ap.parse_args(argv)
    facts = model_facts()
    if a.describe:
        facts["moments"] = moments_from_env()
        print(json.dumps(facts))
        return 0
    if a.file is None or a.key is None:
        ap.error("FILE and KEY.PATH are required")
    if not facts["resolved"]:
        return 0
    doc = yaml.safe_load(a.file.read_text())
    node = doc
    for part in a.key.split("."):
        node = node[part]
    node["logdir"] = facts["logdir"]
    if os.environ.get("MATSIM_HYDRAGNN_CHECKPOINT"):
        node["checkpoint"] = os.environ["MATSIM_HYDRAGNN_CHECKPOINT"]
    if facts["newhead"]:
        node.pop("spin", None)
        node.pop("charge", None)
        if facts["explicit_newhead"]:
            node["newhead_ft_config"] = facts["newhead"]
    else:
        node["spin"] = LEGACY_SPIN
    moments = moments_from_env()
    if facts["magnetic"]:
        need = sorted(set(a.elements) & set(facts["magnetizable_elements"]))
        missing = [e for e in need if not moments or e not in moments]
        if missing:
            print(f"BLOCKED: the model takes magnetic-moment inputs and {a.file.name} holds {missing}; set "
                  f"MATSIM_MLIP_MAGNETIC_MOMENTS (e.g. 'Cr=<muB>' from the campaign's DFT AFM moment)", file=sys.stderr)
            return 9
        if moments:
            node["magnetic_moments"] = {e: v for e, v in moments.items() if e in facts["magnetizable_elements"]}
        if moments and a.moment_pattern:
            from matsim_agents.backends.mlip.config import HydraGNNConfig

            if "moment_pattern" not in HydraGNNConfig.model_fields:
                print(f"BLOCKED: {a.file.name} needs the {a.moment_pattern} moment pattern and this engine has no "
                      "mlip moment_pattern (engine branch mlip-moment-pattern); every Cr site would be "
                      "ferromagnetic", file=sys.stderr)
                return 6
            node["moment_pattern"] = a.moment_pattern
            if a.moment_pattern == "random_signs":
                node["moment_pattern_seed"] = int(os.environ.get("MATSIM_MLIP_DLM_SEED", "7"))
    elif moments:
        print(f"NOTE: MATSIM_MLIP_MAGNETIC_MOMENTS ignored for {a.file.name}: the model has no moment inputs",
              file=sys.stderr)
    a.file.write_text(yaml.safe_dump(doc, sort_keys=False))
    print(f"mlip model -> {a.file} [{a.key}]: newhead={'yes' if facts['newhead'] else 'no'} "
          f"magnetic={'yes' if facts['magnetic'] else 'no'}"
          f"{' pattern=' + node['moment_pattern'] if 'moment_pattern' in node else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
