#!/usr/bin/env python3
"""Plan and generate persistent temperature/agent/tier active-learning inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import yaml
from ase.build import bulk, make_supercell
from ase.io import read, write

TIERS = {54: 3, 128: 4, 250: 5, 432: 6, 1024: 8}
KPOINTS = {54: [6, 6, 6], 128: [5, 5, 5], 250: [4, 4, 4], 432: [3, 3, 3], 1024: [3, 3, 3]}


def propose_compositions(campaign_path: Path, campaign: dict, species: list[str], baseline: list[float], count: int) -> list[dict]:
    tools = Path(__file__).resolve().parents[3] / "tools"
    sys.path.insert(0, str(tools))
    from campaign_agents import graph, llm

    data = graph.load(campaign_path).data
    prompt = {
        "target_alloy_fractions": dict(zip(species, baseline, strict=True)),
        "allowed_elements": species,
        "bounds": {"W": [0.45, 0.75], "Ta": [0.05, 0.25], "Cr": [0.02, 0.12],
                   "V": [0.03, 0.16], "Hf": [0.01, 0.08], "Mo": [0.02, 0.12]},
        "number_of_hypotheses": count,
        "requirements": [
            "Return distinct composition hypotheses near the target alloy.",
            "Include exactly the six allowed elements and fractions summing to 1.",
            "Explain a testable materials-science rationale; do not claim an unmeasured property.",
            "Return JSON: hypotheses=[{composition:{element:fraction}, rationale:string}], pillars:[ids].",
        ],
    }
    reply = llm.propose_json(
        data, "active_learning",
        "Propose bounded composition hypotheses for active-learning coverage. Cite the campaign pillars. "
        "Do not optimize for easier or cheaper DFT; preserve representative coverage including 1,024-atom cells.",
        json.dumps(prompt, sort_keys=True), campaign_dir=campaign_path.parent,
    )
    bounds = prompt["bounds"]
    rows = reply.get("hypotheses")
    if not isinstance(rows, list) or len(rows) < count:
        raise ValueError(f"LLM returned fewer than {count} composition hypotheses")
    result = []
    seen = set()
    for i, row in enumerate(rows[:count]):
        comp = row.get("composition")
        if not isinstance(comp, dict) or set(comp) != set(species):
            raise ValueError(f"composition hypothesis {i} must contain exactly {species}")
        values = {element: float(comp[element]) for element in species}
        for element, value in values.items():
            lo, hi = bounds[element]
            if not lo <= value <= hi:
                raise ValueError(f"hypothesis {i}: {element}={value} is outside [{lo}, {hi}]")
        if not math.isclose(sum(values.values()), 1.0, abs_tol=1e-6):
            raise ValueError(f"hypothesis {i} fractions must sum to 1")
        key = tuple(round(values[element], 6) for element in species)
        if key in seen:
            raise ValueError(f"LLM returned duplicate composition hypothesis {i}")
        seen.add(key)
        result.append({"hypothesis_id": f"H{i:02d}", "composition": values,
                       "rationale": str(row.get("rationale", "")), "pillars": reply.get("pillars"),
                       "pillars_sha256": reply.get("_pillars_sha256")})
    return result


def build_plan(campaign: dict, al_config: dict, hypotheses: list[dict] | None = None) -> dict:
    active = campaign["active_learning"]
    sweep = active["temperature_sweep"]
    count = int(sweep["replicas"])
    low = float(sweep["minimum_C"])
    high = float(sweep["maximum_C"])
    if count < 1 or high < low:
        raise ValueError("invalid temperature sweep")
    temperatures_c = [low] if count == 1 else [low + i * (high - low) / (count - 1) for i in range(count)]
    temperatures_k = [t + 273.15 for t in temperatures_c]
    config = yaml.safe_load((Path(al_config["path"])).read_text()) if "path" in al_config else al_config
    species = list(config["species"])
    fractions = [float(x) for x in config["mc_composition"]]
    tiers = [int(t) for t in campaign["active_learning"]["structure_tiers"]]
    agents = int(active["agents_per_temperature"])
    per_agent = int(active["structures_per_agent"])
    if sum(TIERS[t] <= 0 for t in tiers) or not tiers:
        raise ValueError("unknown or empty structure tier list")
    per_tier = {int(k): int(v) for k, v in active["structures_per_tier"].items()}
    labels = {int(k): int(v) for k, v in active["dft_labels_per_tier"].items()}
    if set(per_tier) != set(tiers) or set(labels) != set(tiers):
        raise ValueError("structures_per_tier and dft_labels_per_tier must name exactly the structure_tiers")
    if sum(per_tier.values()) != per_agent:
        raise ValueError(f"structures_per_tier sums to {sum(per_tier.values())}, not structures_per_agent {per_agent}")
    ordered = sorted(tiers)
    for name, counts in (("structures_per_tier", per_tier), ("dft_labels_per_tier", labels)):
        if any(counts[a] < counts[b] for a, b in zip(ordered, ordered[1:])):
            raise ValueError(f"{name} must not grow with cell size (pyramid)")
    if agents < 1:
        raise ValueError("agents_per_temperature must be positive")
    per_agent_labels = sum(labels.values())
    shapes = {int(k): v for k, v in active["pilots"]["per_tier"].items()}
    shards = []
    for temp_i, (temp_c, temp_k) in enumerate(zip(temperatures_c, temperatures_k, strict=True)):
        for agent_i in range(agents):
            shard_id = f"T{temp_i:02d}-A{agent_i:03d}"
            tier_runs = []
            for tier in tiers:
                tier_runs.append({
                    "tier_sites": tier,
                    "structures": per_tier[tier],
                    "max_dft_labels": labels[tier],
                    "kpoints": KPOINTS[tier],
                    "nodes": int(shapes[tier]["nodes"]),
                    **{key: int(shapes[tier][key]) for key in ("ranks_per_node", "npool") if key in shapes[tier]},
                    "seed_dir": f"temperatures/T{temp_i:02d}/agents/A{agent_i:03d}/tier-{tier}/seeds",
                    "config_file": f"temperatures/T{temp_i:02d}/agents/A{agent_i:03d}/tier-{tier}/al-run.yaml",
                    "run_dir": f"temperatures/T{temp_i:02d}/agents/A{agent_i:03d}/tier-{tier}/run",
                    "temperature_K": round(temp_k, 6),
                })
            shards.append({
                "shard_id": shard_id,
                "temperature_index": temp_i,
                "temperature_C": round(temp_c, 6),
                "temperature_K": round(temp_k, 6),
                "agent_index": agent_i,
                "structures": per_agent,
                "composition_hypothesis": hypotheses[agent_i % len(hypotheses)] if hypotheses else None,
                "max_dft_labels_per_cycle": per_agent_labels,
                "tiers": tier_runs,
            })
    return {
        "schema": "w-alloy-active-learning-fanout.v2",
        "temperature_count": count,
        "agents_per_temperature": agents,
        "structures_per_agent": per_agent,
        "structure_count": len(shards) * per_agent,
        "tier_sites": tiers,
        "structures_per_tier": {str(t): per_tier[t] for t in tiers},
        "dft_labels_per_tier": {str(t): labels[t] for t in tiers},
        "max_dft_labels_per_agent_cycle": per_agent_labels,
        "max_dft_labels_all_shards_one_cycle": len(shards) * per_agent_labels,
        "shards": shards,
    }


def _composition_counts(size: int, fractions: list[float]) -> list[int]:
    raw = [size * value for value in fractions]
    counts = [math.floor(value) for value in raw]
    for index in sorted(range(len(raw)), key=lambda i: (-(raw[i] - counts[i]), i))[: size - sum(counts)]:
        counts[index] += 1
    return counts


def _seed_structure(parent, size: int, repeats: int, species: list[str], fractions: list[float], seed: str):
    atoms = make_supercell(parent, [[repeats, 0, 0], [0, repeats, 0], [0, 0, repeats]])
    counts = _composition_counts(size, fractions)
    order = sorted(range(size), key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).digest())
    symbols = [""] * size
    cursor = 0
    for element, amount in zip(species, counts, strict=True):
        for index in order[cursor : cursor + amount]:
            symbols[index] = element
        cursor += amount
    atoms.set_chemical_symbols(symbols)
    atoms.set_initial_magnetic_moments([1.4 if symbol == "Cr" else 0.0 for symbol in symbols])
    return atoms


def generate(plan: dict, output: Path, composition_config: dict) -> None:
    """Write the plan only; structures are built per tier at runtime by the worker (prepare_tier)."""
    output.mkdir(parents=True, exist_ok=True)
    (output / "fanout-plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")


def prepare_tier(plan: dict, output: Path, composition_config: dict, shard_id: str, tier_sites: int,
                 cycle: int, explore: bool = False) -> Path:
    """Build one tier's starting structures for one cycle and write its al-run.yaml; returns the config path.

    ``explore`` writes the config for a 1-node MD/selection pass whose labels are left for a dft pilot."""
    shard = next(s for s in plan["shards"] if s["shard_id"] == shard_id)
    tier = next(t for t in shard["tiers"] if int(t["tier_sites"]) == int(tier_sites))
    species = list(composition_config["species"])
    parent = bulk("W", "bcc", a=float(composition_config.get("lattice_parameter_A", 3.17)), cubic=True)
    size = int(tier["tier_sites"])
    hypothesis = shard.get("composition_hypothesis")
    composition = hypothesis["composition"] if hypothesis else composition_config["mc_composition"]
    # A hypothesis may omit species it sets to zero.
    fractions = ([float(composition.get(e, 0.0)) for e in species] if isinstance(composition, dict)
                 else [float(x) for x in composition])
    tier_dir = output / tier["seed_dir"] / f"cycle-{cycle:03d}"
    tier_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output / tier["seed_dir"]
    run_dir = run_dir.parent
    seed_paths = []
    for frame_index in range(int(tier["structures"])):
        atoms = _seed_structure(parent, size, TIERS[size], species, fractions,
                                f"{shard_id}:{size}:{cycle}:{frame_index}")
        atoms.info.update({
            "campaign_temperature_C": shard["temperature_C"], "campaign_temperature_K": shard["temperature_K"],
            "agent_shard": shard_id, "tier_sites": size, "cycle": cycle, "structure_index": frame_index,
            "composition_source": "LLM active_learning hypothesis" if hypothesis else "campaign alloy-sro-six-element-lux.yaml",
            "composition_hypothesis": hypothesis.get("hypothesis_id", "baseline") if hypothesis else "baseline",
            "composition_hypothesis_json": json.dumps(hypothesis, sort_keys=True) if hypothesis else "{}",
        })
        seed_path = tier_dir / f"seed-{frame_index:03d}.extxyz"
        write(seed_path, atoms, format="extxyz")
        seed_paths.append(str(seed_path))
    manifest = {**tier, "shard_id": shard_id, "cycle": cycle, "temperature_C": shard["temperature_C"],
                "temperature_K": shard["temperature_K"], "seed_paths": seed_paths,
                "composition_hypothesis": hypothesis,
                "composition": dict(zip(species, _composition_counts(size, fractions)))}
    (tier_dir / "seed-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    config = run_dir / "al-run.yaml"
    cap = int(tier["max_dft_labels"])
    if (run_dir / "cap.json").is_file():
        cap = int(json.loads((run_dir / "cap.json").read_text())["max_dft"])
    elif config.is_file():
        cap = int(yaml.safe_load(config.read_text())["loop"]["max_dft_calculations"])
    al_template = yaml.safe_load((Path(__file__).resolve().parent / "../config/al.yaml").resolve().read_text())
    al_template["md"]["seed_source"] = {"kind": "paths", "paths": seed_paths}
    al_template["md"]["temperature_K"] = float(tier["temperature_K"])
    al_template["vars"]["AL_KPTS"] = str(tier["kpoints"])
    al_template["vars"]["AL_T_K"] = str(tier["temperature_K"])
    al_template["vars"]["AL_N_SELECT"] = str(max(1, cap // 2))
    al_template["vars"]["AL_MAX_DFT"] = str(cap)
    al_template["vars"]["AL_OUT"] = str(run_dir / "run")
    al_template["loop"]["out_dir"] = str(run_dir / "run")
    al_template["loop"]["max_dft_calculations"] = cap
    if "npool" in tier:
        # One pw.x run spans the whole pilot allocation, with this tier's ranks per node (one GPU each).
        dft_pool = al_template["resources"]["pools"]["dft"]
        dft_pool["nodes_per_job"] = int(tier["nodes"])
        dft_pool["devices"] = int(tier["ranks_per_node"])
    if explore:
        al_template["resources"]["pools"]["dft"]["nodes_per_job"] = 1
        # A warm start would move a neighbour's saved state into a label that this pass never runs.
        al_template["dft"]["qe"]["warm_start"] = {"enabled": False}
    config.write_text(yaml.safe_dump(al_template, sort_keys=False))
    return config


def pilot_pools(campaign: dict, reserved_node_hours: float) -> list[tuple[int, int, int, int, str]]:
    """(tier, pilots, nodes, minutes, role) per pool; refuses pools whose node-hours differ from the reservation.

    A tier with ``explore`` gets 1-node explore pilots (MD and selection) beside its full-size dft pilots."""
    _check_tier_shapes(campaign)
    active = campaign["active_learning"]
    spec = active["pilots"]
    tiers = [int(t) for t in active["structure_tiers"]]
    per = {int(k): v for k, v in spec["per_tier"].items()}
    if sorted(per) != sorted(tiers):
        raise ValueError("active_learning.pilots.per_tier must name exactly the structure_tiers")
    pools = []
    for t in tiers:
        explore = per[t].get("explore")
        if active.get("dft_escalation") and not explore:
            explore = {"pilots": per[t]["pilots"], "minutes": per[t]["minutes"]}
        # Explorers first: the submitter makes the tier's dft pilots wait for them to start.
        if explore:
            pools.append((t, int(explore["pilots"]), 1, int(explore["minutes"]), "explore"))
        pools.append((t, int(per[t]["pilots"]), int(per[t]["nodes"]), int(per[t]["minutes"]),
                      "dft" if explore else "full"))
    total = sum(p * n * m / 60 for _, p, n, m, _ in pools)
    declared = next(float(s["node_hours"]) for s in campaign["stages"] if s["id"] == "active_learning")
    if abs(total - declared) > 1e-6:
        raise ValueError(f"pilot pools use {total:g} node-hours, the active_learning stage declares {declared:g}")
    if reserved_node_hours + 1e-6 < total:
        raise ValueError(f"pilot pools need {total:g} node-hours, only {reserved_node_hours:g} reserved")
    return pools


def _check_tier_shapes(campaign: dict, devices_per_node: int = 8) -> None:
    for tier, spec in campaign["active_learning"]["pilots"]["per_tier"].items():
        if ("npool" in spec) != ("ranks_per_node" in spec):
            raise ValueError(f"pilots.per_tier[{tier}]: set npool and ranks_per_node together")
        if "npool" not in spec:
            continue
        rpn, ranks = int(spec["ranks_per_node"]), int(spec["nodes"]) * int(spec["ranks_per_node"])
        if rpn > devices_per_node or ranks % int(spec["npool"]):
            raise ValueError(f"pilots.per_tier[{tier}]: npool {spec['npool']} must divide {ranks} ranks "
                             f"({spec['nodes']} node(s) x {rpn}, at most {devices_per_node} per node)")


def tier_npool(plan: dict, shard_id: str, tier_sites: int) -> int | None:
    shard = next(s for s in plan["shards"] if s["shard_id"] == shard_id)
    tier = next(t for t in shard["tiers"] if int(t["tier_sites"]) == int(tier_sites))
    return tier.get("npool")


def _label_prefix(fanout: Path) -> str:
    """c001-H03- from .../cycle-001/H03/run/active-learning-fanout, so pooled rounds never share frame ids."""
    parts = Path(fanout).resolve().parts
    for k, p in enumerate(parts):
        if p.startswith("cycle-") and k + 1 < len(parts):
            return f"c{p.split('-')[1]}-{parts[k + 1]}-"
    return ""


def collect_labels(plan: dict, fanout: Path, out: Path, prefix: str = "") -> dict:
    """Merge the labelled frames of every shard (engine AL dataset.extxyz) into one round with a manifest."""
    import hashlib

    from ase.io import write

    frames, sources = [], []
    for shard in plan["shards"]:
        for tier in shard["tiers"]:
            dataset = fanout / tier["run_dir"] / "dataset.extxyz"
            if not dataset.is_file() or not dataset.stat().st_size:
                continue
            for i, atoms in enumerate(read(dataset, index=":", format="extxyz")):
                atoms.info["frame_id"] = f"{prefix}{shard['shard_id']}-t{tier['tier_sites']}-{i:05d}"
                atoms.info["family"] = "active_learning"
                frames.append(atoms)
            sources.append(str(dataset))
    out.mkdir(parents=True, exist_ok=True)
    if frames:
        write(out / "labelled.extxyz", frames, format="extxyz")
    else:
        (out / "labelled.extxyz").write_text("")
    digest = hashlib.sha256((out / "labelled.extxyz").read_bytes()).hexdigest()
    manifest = {"source": "active_learning_fanout collect",
                "status": "collected" if frames else "no_new_labels",
                "validation_claim": "none: zero selections do not establish model accuracy",
                "frames": {f.info["frame_id"]: {"training": True, "family": "active_learning"} for f in frames},
                "datasets": sources, "labelled_sha256": digest}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {"frames": len(frames), "datasets": len(sources), "out": str(out)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("alloy_config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--generate", action="store_true", help="generate all seed frames (large persistent output)")
    parser.add_argument("--llm", action="store_true", help="ask the campaign's active_learning LLM for bounded composition hypotheses")
    parser.add_argument("--hypotheses", type=int, default=10)
    parser.add_argument("--reuse-hypotheses", action="store_true",
                        help="reuse OUTPUT/composition-hypotheses.json instead of a new LLM proposal")
    parser.add_argument("--pilot-pools", type=float, metavar="RESERVED_NODE_HOURS",
                        help="print 'tier pilots nodes minutes' per tier, checked against the reservation")
    parser.add_argument("--collect", type=Path, metavar="OUT", help="merge shard labels into OUT/labelled.extxyz")
    parser.add_argument("--npool", nargs=2, metavar=("SHARD", "TIER"), help="the tier's pw.x npool (empty when unset)")
    parser.add_argument("--prepare", nargs=3, metavar=("SHARD", "TIER", "CYCLE"),
                        help="runtime: build one tier's structures for one cycle from the saved plan")
    parser.add_argument("--explore", action="store_true", help="with --prepare: config for a 1-node explore pass")
    parser.add_argument("--gate", action="store_true", help="close the branch candidate pool before DFT dispatch")
    args = parser.parse_args()
    if args.gate:
        from dft_escalation import freeze
        campaign = yaml.safe_load(args.campaign.read_text())
        result = freeze(args.output, json.loads((args.output / "fanout-plan.json").read_text()),
                        campaign["active_learning"]["dft_escalation"])
        print("explore" if result is None else "dft" if result["escalated"] else "complete")
        return
    if args.pilot_pools is not None:
        campaign_data = yaml.safe_load(args.campaign.read_text())
        try:
            pools = pilot_pools(campaign_data, args.pilot_pools)
        except ValueError as exc:
            raise SystemExit(f"BLOCKED: {exc}") from None
        print("\n".join(" ".join(str(v) for v in row) for row in pools))
        return
    if args.collect is not None:
        print(json.dumps(collect_labels(json.loads((args.output / "fanout-plan.json").read_text()), args.output,
                                        args.collect, prefix=_label_prefix(args.output)), sort_keys=True))
        return
    if args.npool:
        npool = tier_npool(json.loads((args.output / "fanout-plan.json").read_text()), args.npool[0], int(args.npool[1]))
        print("" if npool is None else npool)
        return
    alloy = yaml.safe_load(args.alloy_config.read_text())
    if args.prepare:
        plan = json.loads((args.output / "fanout-plan.json").read_text())
        shard_id, tier_sites, cycle = args.prepare
        print(prepare_tier(plan, args.output, alloy, shard_id, int(tier_sites), int(cycle), explore=args.explore))
        return
    campaign = yaml.safe_load(args.campaign.read_text())
    species = list(alloy["species"])
    branch = os.environ.get("ALLOY_COMPOSITION_JSON")
    # The hypothesis level sets the branch composition; every shard of this branch uses it.
    hypotheses = ([{"hypothesis_id": os.environ.get("ALLOY_ID", "branch"),
                    "composition": {k: float(v) for k, v in json.loads(branch).items()}}] if branch else [])
    if args.reuse_hypotheses and not branch:
        hypotheses = json.loads((args.output / "composition-hypotheses.json").read_text())
    _check_tier_shapes(campaign)
    plan = build_plan(campaign, alloy, hypotheses)
    plan["composition_hypotheses"] = hypotheses
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "composition-hypotheses.json").write_text(json.dumps(hypotheses, indent=2, sort_keys=True) + "\n")
    if args.generate:
        generate(plan, args.output, alloy)
    else:
        (args.output / "fanout-plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: plan[k] for k in ("temperature_count", "agents_per_temperature", "structures_per_agent", "structure_count", "max_dft_labels_all_shards_one_cycle")}, sort_keys=True))


if __name__ == "__main__":
    main()
