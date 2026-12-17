#!/usr/bin/env python3
"""Create deterministic BCC seed structures for a validated AL selection."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import yaml
from ase.build import bulk, make_supercell
from ase.io import write


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit("usage: prepare_al_seeds.py CAMPAIGN_DIR OUT_DIR SELECTION_JSON")
    campaign_dir, output_dir = Path(sys.argv[1]), Path(sys.argv[2])
    selection_path = Path(sys.argv[3])
    selection = json.loads(selection_path.read_text())
    tier, temperature = int(selection["tier_sites"]), int(selection["temperature_K"])
    policy = yaml.safe_load((campaign_dir / "config" / "al-agent-lux.yaml").read_text())
    if tier not in policy["cycle_selection"]["allowed_tiers"]:
        raise SystemExit(f"AL tier {tier} is outside the campaign exploration policy")
    config = Path(os.environ.get("ALLOY_CONFIG", campaign_dir / "config" / "alloy-sro-six-element-lux.yaml"))
    data = yaml.safe_load(config.read_text())
    size_counts = {54: (3, 3, 3), 128: (4, 4, 4), 250: (5, 5, 5), 432: (6, 6, 6), 1024: (8, 8, 8)}
    if tier not in size_counts:
        raise SystemExit(f"unsupported AL tier {tier}; configured tiers: {sorted(size_counts)}")
    repeats = size_counts[tier]
    parent = bulk("W", "bcc", a=float(data["lattice_parameter_A"]), cubic=True)
    cell = make_supercell(parent, [[repeats[0], 0, 0], [0, repeats[1], 0], [0, 0, repeats[2]]])
    species = list(data["species"])
    fractions = list(map(float, data["mc_composition"]))
    raw_counts = [tier * f for f in fractions]
    counts = [int(value) for value in raw_counts]
    remainder = tier - sum(counts)
    order = sorted(range(len(species)), key=lambda i: (-(raw_counts[i] - counts[i]), i))
    for index in order[:remainder]:
        counts[index] += 1
    if sum(counts) != tier:
        raise SystemExit(f"composition apportionment failed for tier {tier}: {counts}")
    result = []
    seed_count = int(yaml.safe_load((campaign_dir / "config" / "al-agent-lux.yaml").read_text())
                     ["cycle_selection"]["seed_count"])
    for seed in range(seed_count):
        atoms = cell.copy()
        order = sorted(range(tier), key=lambda index: hashlib.sha256(f"w-alloy-al-seed-{seed}-{index}".encode()).digest())
        symbols = [""] * tier
        cursor = 0
        for element, count in zip(species, counts):
            for index in order[cursor:cursor + count]:
                symbols[index] = element
            cursor += count
        atoms.set_chemical_symbols(symbols)
        atoms.info.update({"al_seed": seed, "tier_sites": tier, "temperature_K": temperature,
                   "composition_source": str(config), "selection_source": str(selection_path)})
        result.append(atoms)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"seeds-t{tier}.extxyz"
    write(path, result, format="extxyz")
    record = {"seed_file": str(path), "tier_sites": tier, "temperature_K": temperature,
              "target_fractions": dict(zip(species, fractions)),
              "realized_counts": dict(zip(species, counts)),
              "realized_fractions": {element: count / tier for element, count in zip(species, counts)},
              "n_structures": len(result),
              "selection": selection,
              "method": "deterministic SHA-256 ordering on bcc parent; no physics parameters inferred"}
    (output_dir / f"seeds-t{tier}.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())