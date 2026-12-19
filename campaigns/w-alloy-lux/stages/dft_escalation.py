"""Branch/cycle DFT authorization; exploration never consumes the label quota."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
from ase.neighborlist import neighbor_list


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def environment_key(candidate):
    atoms = candidate.atoms
    species = atoms.get_chemical_symbols()
    centers, neighbors, distances = neighbor_list("ijd", atoms, 3.5)
    environments = [[] for _ in atoms]
    for center, neighbor, distance in zip(centers, neighbors, distances, strict=True):
        environments[center].append((species[neighbor], int(round(float(distance) / 0.1))))
    signatures = sorted((species[index], sorted(environment)) for index, environment in enumerate(environments))
    magnetic = candidate.magnetic_config.model_dump(mode="json") if candidate.magnetic_config else None
    return hashlib.sha256(json.dumps([sorted(Counter(species).items()), signatures, magnetic], sort_keys=True).encode()).hexdigest()


def capture(cfg, candidates, scores, fanout, tier, run):
    from matsim_agents.workflows.active_learning.labelling import _save_pending_selection
    from matsim_agents.workflows.active_learning.magnetic_states import expand_magnetic_states

    fanout, run = Path(fanout), Path(run)
    relative = run.relative_to(fanout)
    key = str(relative).replace("/", "--")
    flagged = []
    screened = []
    for candidate, score in zip(candidates, scores, strict=True):
        uncertainty = float(score) if np.isfinite(score) else None
        candidate.uncertainty = uncertainty
        screened.append({"candidate_id": candidate.candidate_id, "uncertainty": uncertainty})
        if uncertainty is not None and uncertainty >= cfg.acquisition.min_uncertainty_eV_per_A:
            flagged.append(candidate)
    expanded = expand_magnetic_states(flagged, cfg.magnetism) if cfg.magnetism else flagged
    parent_scores = {candidate.candidate_id: candidate.uncertainty for candidate in flagged}
    for candidate in expanded:
        if candidate.uncertainty is None:
            candidate.uncertainty = parent_scores.get(candidate.metadata.get("magnetic_parent_candidate_id"))
    pool = fanout / "escalation/pool"
    pool.mkdir(parents=True, exist_ok=True)
    payload = pool / f"{key}.candidates.json"
    temporary = payload.with_name(payload.name + f".{os.getpid()}.tmp")
    _save_pending_selection(temporary, expanded)
    os.replace(temporary, payload)
    atomic(pool / f"{key}.json", json.dumps({"run": str(relative), "tier": int(tier),
           "temperature": relative.parts[1], "screened": screened, "flagged": len(flagged),
           "labels": len(expanded), "candidates": payload.name}, sort_keys=True))
    return []


def freeze(fanout, plan, policy):
    """Return None while exploration is open; otherwise return the committed ledger."""
    from matsim_agents.workflows.active_learning.labelling import _load_pending_selection

    fanout = Path(fanout)
    directory = fanout / "escalation"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = directory / "ledger.json"
        if ledger.exists():
            result = json.loads(ledger.read_text())
            install(fanout, plan, result)
            return result
        started = directory / "started"
        if not started.exists():
            atomic(started, str(time.time()))
        expected = sum(len(shard["tiers"]) for shard in plan["shards"])
        explored = len(list((fanout / "claims").glob("t*-*/explored")))
        if explored < expected and time.time() - float(started.read_text()) < int(policy["exploration_seconds"]):
            return None
        quotas = {int(tier): int(count) for tier, count in policy["per_tier"].items()}
        if quotas != {54: 30, 128: 20} or sum(quotas.values()) != int(policy["max_labels"]):
            raise ValueError("DFT escalation requires exactly 50 labels split 54:30, 128:20")
        candidates, screened, flagged = [], 0, 0
        for record_path in sorted((directory / "pool").glob("*.json")):
            if record_path.name.endswith(".candidates.json"):
                continue
            record = json.loads(record_path.read_text())
            screened += len(record["screened"])
            flagged += record["flagged"]
            for candidate in _load_pending_selection(record_path.parent / record["candidates"]):
                if candidate.uncertainty is None or not math.isfinite(candidate.uncertainty):
                    continue
                candidates.append((record, candidate))
        candidates.sort(key=lambda item: (-item[1].uncertainty, item[0]["run"], item[1].candidate_id))
        unique, seen = [], set()
        for record, candidate in candidates:
            key = (record["tier"], environment_key(candidate))
            if key not in seen:
                unique.append((record, candidate))
                seen.add(key)
        selected = []
        for tier, quota in quotas.items():
            available = [item for item in unique if item[0]["tier"] == tier]
            temperatures = sorted({item[0]["temperature"] for item in available})
            protected = [next(item for item in available if item[0]["temperature"] == temperature)
                         for temperature in temperatures]
            protected.sort(key=lambda item: -item[1].uncertainty)
            chosen = protected[:quota]
            identities = {(item[0]["run"], item[1].candidate_id) for item in chosen}
            for item in available:
                if len(chosen) >= quota:
                    break
                identity = (item[0]["run"], item[1].candidate_id)
                if identity not in identities:
                    chosen.append(item)
                    identities.add(identity)
            selected.extend(chosen)
        authorized = {}
        selected_ids = set()
        for record, candidate in selected:
            authorized.setdefault(record["run"], []).append(candidate.candidate_id)
            selected_ids.add((record["run"], candidate.candidate_id))
        excluded = [candidate.uncertainty for record, candidate in candidates
                    if (record["run"], candidate.candidate_id) not in selected_ids]
        result = {"schema": "branch-dft-escalation/1", "max_labels": 50,
                  "per_tier": {str(tier): count for tier, count in quotas.items()},
                  "screened": screened, "flagged": flagged, "expanded_labels": len(candidates),
                  "deduplicated": len(unique), "escalated": len(selected), "authorized": authorized,
                  "best_excluded_uncertainty": max(excluded, default=None),
                  "explored_shards": explored, "expected_shards": expected,
                  "closed_at": time.time(), "coverage_policy": "one per available temperature per tier before rank fill"}
        atomic(ledger, json.dumps(result, indent=2, sort_keys=True))
        install(fanout, plan, result)
        return result


def install(fanout, plan, ledger):
    directory = fanout / "escalation"
    if (directory / "installed").exists():
        return
    for index, shard in enumerate(plan["shards"]):
        for tier in shard["tiers"]:
            claim = fanout / f"claims/t{tier['tier_sites']}-{index}"
            claim.mkdir(parents=True, exist_ok=True)
            if ledger["authorized"].get(tier["run_dir"]):
                (claim / "done").unlink(missing_ok=True)
                atomic(claim / "attempts", "0")
                (claim / "heartbeat").unlink(missing_ok=True)
                atomic(Path(str(claim) + ".needs-dft"), "authorized by escalation/ledger.json\n")
                os.utime(claim, (0, 0))
            else:
                Path(str(claim) + ".needs-dft").unlink(missing_ok=True)
                atomic(claim / "done", "not escalated; no accuracy claim\n")
    atomic(directory / "installed", "complete\n")


def authorize(cfg, fanout, run):
    from matsim_agents.workflows.active_learning.labelling import _load_pending_selection, _save_pending_selection

    fanout, run = Path(fanout), Path(run)
    ledger = json.loads((fanout / "escalation/ledger.json").read_text())
    allowed = ledger["authorized"].get(str(run.relative_to(fanout)), [])
    counts = Counter()
    for relative, identifiers in ledger["authorized"].items():
        parts = Path(relative).parts
        tiers = [part for part in parts if part.startswith("tier-")]
        if len(tiers) != 1 or tiers[0] not in ("tier-54", "tier-128") or len(set(identifiers)) != len(identifiers):
            raise ValueError("invalid authorization entry")
        counts[int(tiers[0].split("-")[1])] += len(identifiers)
    if (ledger["max_labels"] != 50 or ledger["per_tier"] != {"54": 30, "128": 20}
            or ledger["escalated"] > 50 or counts[54] > 30 or counts[128] > 20
            or sum(counts.values()) != ledger["escalated"]):
        raise ValueError("invalid escalation ledger")
    if not allowed:
        raise ValueError("shard has no DFT authorization")
    key = str(run.relative_to(fanout)).replace("/", "--")
    candidates = _load_pending_selection(fanout / f"escalation/pool/{key}.candidates.json")
    selected = [candidate for candidate in candidates if candidate.candidate_id in allowed]
    if len(selected) != len(allowed):
        raise ValueError("authorized candidates missing from pool")
    iteration = run / "iteration_0000"
    iteration.mkdir(parents=True, exist_ok=True)
    cfg.loop.max_dft_calculations = len(allowed)
    cfg.acquisition.n_select = len(allowed)
    cfg.loop.n_iterations = 1
    cfg.loop.resume = True
    state_path = iteration / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if state.get("status") == "complete" and set(state.get("selected_candidate_ids") or []) == set(allowed):
        return
    if state.get("status") == "complete":
        # The explore pass completed this iteration with an empty in-shard selection; label the authorized pool.
        os.replace(state_path, iteration / "state.explore.json")
        (iteration / "pending-selection.json").unlink(missing_ok=True)
    if not (iteration / "pending-selection.json").exists():
        _save_pending_selection(iteration / "pending-selection.json", selected)
        atomic(iteration / "state.json", json.dumps({"iteration": 0, "status": "deferred"}))
    pending = _load_pending_selection(iteration / "pending-selection.json")
    if {candidate.candidate_id for candidate in pending} != set(allowed):
        raise ValueError("pending selection differs from branch authorization")