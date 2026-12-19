#!/usr/bin/env python3
"""Studio-side file plumbing between the engine's cascade, build-sources and cluster-dynamics steps.
It transcribes engine records and adds no physics.

    kinetics_inputs.py check CONFIG SECTION|- [--spectrum S] exit 5 while SECTION holds an unset (null) value;
                                                         with --spectrum, list the species that need a mapping
    kinetics_inputs.py section CONFIG SECTION OUT        write one section of CONFIG as its own YAML/JSON file
    kinetics_inputs.py merge-sources CD_IN SOURCES CD_OUT    add build-sources SourceTerms to a cluster-dynamics config

Records used, all in the engine at the pin:
- The build-sources ``--yields`` file is written by the engine (``kinetics write-yields``, with the spectrum identity),
  not here: a transcription without that identity is refused by build-sources.
- build-sources output ``source_terms``: SourceTerm (state_key, rate_per_s, reservoir, basis), the same fields as the
  cluster-dynamics ``sources`` entries, whose ``state`` is the NAME of a declared state; names are matched by key.
"""

from __future__ import annotations

import json
import math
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


def prepare_network(config: Path, network: Path, manifest: Path, out: Path) -> int:
    cfg = _load(config)
    raw = json.loads(network.read_text())
    entries = {item["entry_id"]: item for item in json.loads(manifest.read_text())["entries"]}

    def normalise(value):
        return {
            "n_vacancies": int(value.get("n_vacancies", 0)),
            "n_helium": int(value.get("n_helium", 0)),
            "n_hydrogen": int(value.get("n_hydrogen", 0)),
            "n_interstitials": int(value.get("n_interstitials", 0)),
            "solutes": dict(value.get("solutes") or {}),
            "environment": value["environment"],
        }

    def inventory(state):
        config_id = (state.get("config_id") or "").split("->", 1)[0]
        entry = entries.get(config_id)
        if entry is None:
            sys.exit(f"{network}: state {state['state_id']} config {config_id!r} is absent from {manifest}")
        # ref_keys of a single defect are aliases (e.g. I_<110>, I): the last one is the generic defect.
        tokens = list(entry.get("components") or entry.get("ref_keys", [])[-1:])
        vacancies = sum(token == "V" for token in tokens)
        interstitials = sum(token == "I" or token.startswith("I_") for token in tokens)
        helium = sum(token == "He_int" for token in tokens)
        hydrogen = sum(token == "H_int" for token in tokens)
        solutes = {}
        environment = "bulk"
        for token in tokens:
            if not token.endswith("_sub"):
                continue
            symbol = token.removesuffix("_sub")
            if symbol == "V":  # V is the vacancy label in ClusterState: a V solute is an environment
                environment = "V_solute"
            else:
                solutes[symbol] = solutes.get(symbol, 0) + 1
        return normalise({
            "n_vacancies": vacancies, "n_helium": helium, "n_hydrogen": hydrogen,
            "n_interstitials": interstitials, "solutes": solutes, "environment": environment,
        })

    states = {name: normalise(value) for name, value in (cfg.get("states") or {}).items()}
    state_map = {}
    by_inventory = {json.dumps(value, sort_keys=True): name for name, value in states.items()}
    for state in raw["states"]:
        value = inventory(state)
        key = json.dumps(value, sort_keys=True)
        name = by_inventory.get(key)
        if name is None:
            name = f"network_{len(by_inventory):03d}"
            by_inventory[key] = name
            states[name] = value
        state_map[state["state_id"]] = name

    catalog_states = {s["state_id"] for s in raw["states"] if "->" not in (s.get("config_id") or "")}
    transport = {"v": {}, "i": {}}
    contributions = []
    temperature = float(cfg["temperature_K"])
    for event in raw["events"]:
        evidence = event.get("evidence")
        if evidence is None or event["source_id"] not in catalog_states:
            continue
        name = state_map[event["source_id"]]
        barrier = float(evidence["forward_barrier_eV"])
        if name != state_map[event["target_id"]] or name not in transport:
            continue
        if evidence.get("neb_state") not in ("converged_unqualified", "qualified"):
            continue
        frequency = event.get("attempt_frequency_hz")
        distance = (event.get("provenance") or {}).get("hop_distance")
        if frequency is None or distance is None:
            continue
        frequency, distance = float(frequency), float(distance) * 1e-10
        if not all(math.isfinite(value) for value in (barrier, frequency, distance)):
            raise ValueError("nonfinite transport evidence")
        if barrier < 0 or frequency <= 0 or distance <= 0:
            raise ValueError("invalid transport evidence")
        rate = frequency * int(event.get("multiplicity", 1)) * math.exp(-barrier / (8.617333262145e-5 * temperature))
        diffusion = rate * distance ** 2 / 6
        states = transport[name]
        states[event["source_id"]] = states.get(event["source_id"], 0.0) + diffusion
        contributions.append({"event": event["transition_id"], "state": name, "rate_per_s": rate,
                              "distance_m": distance, "diffusion_m2_s": diffusion,
                              "prefactor_note": event.get("prefactor_note")})
    fallbacks = []
    for mobility in cfg.get("mobilities") or []:
        represented = transport.get(mobility["state"], {})
        if represented:
            mobility.pop("migration_barrier_eV", None)
            mobility.pop("prefactor_m2_s", None)
            mobility["diffusivity_m2_s"] = sum(represented.values()) / len(represented)
            mobility["table_temperature_K"] = temperature
            mobility["qualification"] = "exploratory"
            mobility["evidence_ref"] = f"uncorrelated 3D hop sum from {network}; equal source-state weights; no correlation correction"
        else:
            fallbacks.append(dict(mobility))
            print(f"WARNING: no complete converged hop-rate evidence for state {mobility['state']} in {network}; "
                  f"keeping the configured {mobility['migration_barrier_eV']} eV ({mobility['evidence_ref']})")

    cfg["states"] = states
    cfg["transition_network"]["network"] = str(network.resolve())
    cfg["transition_network"]["state_map"] = state_map
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    out.with_name("mobility-provenance.json").write_text(json.dumps({
        "method": "uncorrelated_3D_hop_sum", "temperature_K": temperature,
        "limitations": ["Only enumerated hops contribute; missing symmetry partners are not invented.",
                        "Equal weights across represented catalog states; no network correlation correction."],
        "contributions": contributions, "literature_fallbacks": fallbacks,
    }, indent=2) + "\n")
    print(f"cluster-dynamics network: mapped {len(state_map)} hashed states to {len(states)} inventories")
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
    if cmd == "merge-sources" and len(args) == 3:
        return merge_sources(*map(Path, args))
    if cmd == "prepare-network" and len(args) == 4:
        return prepare_network(*map(Path, args))
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
