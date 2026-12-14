#!/usr/bin/env python3
"""Render engine configs from the catalog manifest (matsim-agents.defect-catalog/1; workflows/defect_catalog.py:25-26).
  render_defect_configs.py neb  <catalog_dir> <template> <out.yaml>   fills @@CATALOG@@ and @@TRANSITIONS@@
  render_defect_configs.py kmc  <catalog_dir> <template> <network.json> <out.yaml> [label_or_entry_id]
Transitions (neb_mlip.py TransitionSpec): `hops` for every vacancy-type entry present (vacancy, divacancy, solute-vacancy exchange per
solute, He/H-vacancy complexes) and `dumbbell` rotations built from the dumbbell's two atom_ids (closest pair in the structure).
Entries are referenced by label (neb_mlip.py:166 accepts label or entry_id); KMC initial_state must be the entry_id."""
import json, math, pathlib, sys
import yaml

mode, cat = sys.argv[1], pathlib.Path(sys.argv[2])
manifest = json.loads((cat / "manifest.json").read_text())
by_label = {e["label"]: e for e in manifest["entries"]}

if mode == "neb":
    template, out = pathlib.Path(sys.argv[3]).read_text(), sys.argv[4]
    labels = ["V1", "V2_1nn", "V2_2nn"]
    labels += [l for l in by_label if l.endswith("-V_1nn")]            # solute-vacancy exchange, every solute incl. Re/Os
    labels += [l for l in by_label if l in ("V1He1", "V1H1", "V2He1", "V2H1")]
    # An unconverged catalog relaxation makes the NEB start uphill of its own path: no barrier is measurable from it.
    results = manifest.get("results") or {}
    if (manifest.get("relax") or {}) and results:
        unrelaxed = [l for l in labels if l in by_label and not (results.get(by_label[l]["entry_id"]) or {}).get("converged")]
        if unrelaxed:
            sys.exit(f"FAIL: catalog relaxation did not converge for NEB endpoint(s) {unrelaxed} in {cat}/manifest.json; "
                     "raise relax.max_steps in config/defect-catalog-lux.yaml and rerun defect_catalog")
    ts = [{"label": f"hop-{l}", "hops": {"entry": l, "max_hops": 2}, **({"mechanism": "divacancy_hop"} if l.startswith("V2") else {})}
          for l in labels if l in by_label]
    from ase.io import read
    for l, axis in (("I_111", [1.0, 1.0, 0.0]), ("I_110", [1.0, 1.0, 1.0])):
        e = by_label.get(l)
        if not e:
            continue
        at = read(cat / e["path"], format="extxyz")
        ids = at.arrays["atom_id"]
        best = min(((at.get_distance(i, j, mic=True), i, j) for i in range(len(at)) for j in range(i + 1, len(at))), key=lambda t: t[0])
        ts.append({"label": f"rotate-{l}", "mechanism": "dumbbell_rotation",
                   "dumbbell": {"entry": l, "atom_ids": [int(ids[best[1]]), int(ids[best[2]])], "new_axis": axis}})
    body = yaml.safe_dump(ts, default_flow_style=None, sort_keys=False)
    body = "".join("  " + ln + "\n" for ln in body.splitlines())
    pathlib.Path(out).write_text(template.replace("@@CATALOG@@", str(cat)).replace("@@TRANSITIONS@@", body.rstrip("\n")))
    print(f"{len(ts)} transitions -> {out}")
elif mode == "kmc":
    template, network, out = pathlib.Path(sys.argv[3]).read_text(), sys.argv[4], sys.argv[5]
    want = sys.argv[6] if len(sys.argv) > 6 else "V1"
    ent = by_label.get(want) or next((e for e in manifest["entries"] if e["entry_id"] == want), None)
    if ent is None:
        sys.exit(f"initial state {want!r} is neither a label nor an entry_id in {cat}/manifest.json")
    pathlib.Path(out).write_text(template.replace("@@NETWORK@@", network).replace("@@INITIAL_STATE@@", ent["entry_id"]))
    print(f"initial_state {ent['entry_id']} (label {ent['label']}) -> {out}")
else:
    sys.exit("mode must be neb or kmc")
