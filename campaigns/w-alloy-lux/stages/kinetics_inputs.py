#!/usr/bin/env python3
"""Studio-side file plumbing between the engine's cascade, build-sources and cluster-dynamics steps.
It transcribes engine records and adds no physics.

    kinetics_inputs.py check CONFIG SECTION|- [--spectrum S] exit 5 while SECTION holds an unset (null) value;
                                                         with --spectrum, list the species that need a mapping
    kinetics_inputs.py section CONFIG SECTION OUT        write one section of CONFIG as its own YAML/JSON file
    kinetics_inputs.py yields REPORT OUT                 cascade report.json (cascade_sources) -> build-sources --yields
    kinetics_inputs.py merge-sources CD_IN SOURCES CD_OUT    add build-sources SourceTerms to a cluster-dynamics config

Records used, all in the engine at the pin:
- report.json ``cascade_sources.observables.<obs>``: ``yield_bins`` (asdict YieldBin) and ``source`` (asdict
  DefectSource: defect_class, material, temperature_K, cascade_provenance), workflows/radiation/source_terms.py.
- ``--yields`` layout: ``tables`` of defect_class, material, temperature_K, cascade_provenance, bins
  (workflows/radiation/build_sources.py load_yield_tables).
- build-sources output ``source_terms``: SourceTerm (state_key, rate_per_s, reservoir, basis), the same fields as the
  cluster-dynamics ``sources`` entries, whose ``state`` is the NAME of a declared state; names are matched by key.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

BLOCKED = 5


def _load(path: Path):
    text = path.read_text()
    return json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)


def _nulls(node, prefix=""):
    if node is None:
        yield prefix or "<root>"
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from _nulls(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _nulls(v, f"{prefix}[{i}]")


def check(config: Path, section: str, spectrum: Path | None) -> int:
    doc = _load(config)
    if section == "-":  # the whole document
        doc = {"-": doc}
    if section not in doc:
        sys.exit(f"{config}: no {section!r} section")
    if spectrum is not None:
        spec = json.loads(spectrum.read_text())
        host = set(spec["scenario"]["composition"])
        need: dict[str, set] = {}
        for s in spec["spectra"]:
            kind, el = s.get("product_kind"), s["species"]["element"]
            if kind == "emitted_light_ion" or (kind == "transmutation_daughter" and el not in host):
                need.setdefault(kind, set()).add(el)
        for kind, els in sorted(need.items()):
            print(f"spectrum {spectrum.name}: {kind} species needing a mapping: {sorted(els)}")
    unset = list(_nulls(doc[section]))
    if unset:
        print(f"BLOCKED: {config.name} [{section}] has unset campaign decisions (no defaults are assumed):")
        for u in unset:
            print(f"  {u}")
        return BLOCKED
    return 0


def section(config: Path, name: str, out: Path) -> int:
    data = _load(config)[name]
    out.write_text(json.dumps(data, indent=2) + "\n" if out.suffix == ".json" else yaml.safe_dump(data, sort_keys=False))
    return 0


def yields(report: Path, out: Path) -> int:
    cs = json.loads(report.read_text()).get("cascade_sources")
    if not cs or cs.get("status") == "unavailable":
        reason = (cs or {}).get("reason", "the cascade config had no cascade_sources block")
        sys.exit(f"{report}: no cascade yields ({reason})")
    tables = []
    for obs, rec in sorted(cs["observables"].items()):
        # Species or pair sources split the counts (host_/unpaired_ bins): which table build-sources should get is a
        # decision for the campaign, so refuse rather than pick one.
        split = sorted(k for k in rec if k.endswith("yield_bins") and k != "yield_bins")
        if split:
            sys.exit(f"{report}: {obs} has split yields {split}; choose explicitly, not transcribed")
        src = rec["source"]
        tables.append({"defect_class": src["defect_class"], "material": src["material"],
                       "temperature_K": src["temperature_K"], "cascade_provenance": src["cascade_provenance"],
                       "bins": rec["yield_bins"]})
    out.write_text(json.dumps({"source_report": str(report), "status": cs.get("status"), "tables": tables}, indent=2) + "\n")
    print(f"yields: {len(tables)} tables ({', '.join(t['defect_class'] for t in tables)}) -> {out}")
    return 0


def merge_sources(cd_in: Path, sources: Path, cd_out: Path) -> int:
    from matsim_agents.science.kinetics.cluster_dynamics import ClusterState

    cfg = _load(cd_in)
    by_key = {ClusterState(**v).key: name for name, v in (cfg.get("states") or {}).items()}
    terms = json.loads(sources.read_text())["source_terms"]
    have = {(s["state"], s["reservoir"]) for s in cfg.get("sources") or []}
    added = []
    for t in terms:
        name = by_key.get(t["state_key"])
        if name is None:
            sys.exit(f"source state {t['state_key']!r} is not declared in {cd_in.name} states {sorted(by_key.values())}")
        if (name, t["reservoir"]) in have:
            sys.exit(f"{cd_in.name} already has a source for {name} from {t['reservoir']}; keep one")
        added.append({"state": name, "rate_per_s": t["rate_per_s"], "reservoir": t["reservoir"],
                      "basis": f"{t['basis']} [kinetics build-sources {sources.name}]"})
    cfg["sources"] = [*(cfg.get("sources") or []), *added]
    cd_out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"cluster-dynamics sources: +{len(added)} from {sources.name} -> {cd_out}")
    return 0


def main(argv: list[str]) -> int:
    if not argv:
        sys.exit(__doc__)
    cmd, args = argv[0], argv[1:]
    if cmd == "check" and len(args) in (2, 4):
        spec = Path(args[3]) if len(args) == 4 and args[2] == "--spectrum" else None
        return check(Path(args[0]), args[1], spec)
    if cmd == "section" and len(args) == 3:
        return section(Path(args[0]), args[1], Path(args[2]))
    if cmd == "yields" and len(args) == 2:
        return yields(Path(args[0]), Path(args[1]))
    if cmd == "merge-sources" and len(args) == 3:
        return merge_sources(*map(Path, args))
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
