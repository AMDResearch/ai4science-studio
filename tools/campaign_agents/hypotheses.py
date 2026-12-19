"""Hypothesis level: one full campaign replica per composition hypothesis, all advanced concurrently.

Cycle N: every hypothesis branch runs the whole campaign stage graph in its own OUTPUT_DIR (spectrum, structures,
active learning, HPO, physics, kinetics, material scoring) with ALLOY_COMPOSITION_JSON set to its composition. When
every branch has a material-classification result, the hypothesis agent (Opus) reads all scores and writes the
hypotheses of cycle N+1, which start fresh branches. Branches share the campaign's signed budget: each branch's
agents/approvals and agents/ledger.jsonl are links to the campaign-level ones.
"""
from __future__ import annotations

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import coordinator

SPECIES = ["W", "Ta", "V", "Cr", "Ti", "Hf", "Mo"]
BOUNDS = {element: (0.0, 1.0) for element in SPECIES}
SCORE = "material-classification/material-classification.json"
DAMAGE = "radiation/demo-sector/armour-damage.json"


def cycle_dir(root: Path, cycle: int) -> Path:
    return Path(root) / "hypotheses" / f"cycle-{cycle:03d}"


def validate(rows: list, count: int) -> list[dict]:
    if not isinstance(rows, list) or len(rows) < count:
        raise ValueError(f"fewer than {count} hypotheses")
    out, seen = [], set()
    for i, row in enumerate(rows[:count]):
        comp = row.get("composition")
        if not isinstance(comp, dict) or not comp or set(comp) - set(SPECIES):
            raise ValueError(f"hypothesis {i} must use a subset of {SPECIES}")
        values = {e: float(comp.get(e, 0.0)) for e in SPECIES}
        for e, v in values.items():
            if not BOUNDS[e][0] <= v <= BOUNDS[e][1]:
                raise ValueError(f"hypothesis {i}: {e}={v} outside {BOUNDS[e]}")
        total = sum(values.values())
        # LLM fractions are rounded; renormalise small drift, reject a real error.
        if not math.isfinite(total) or not math.isclose(total, 1.0, abs_tol=0.02):
            raise ValueError(f"hypothesis {i} fractions must sum to 1 (got {total})")
        values = {e: v / total for e, v in values.items()}
        if sum(value > 0 for value in values.values()) < 2 and values["W"] != 1.0:
            raise ValueError(f"hypothesis {i} must be an alloy or the pure-W control")
        key = tuple(round(values[e], 6) for e in SPECIES)
        if key in seen:
            raise ValueError(f"duplicate hypothesis {i}")
        seen.add(key)
        out.append({"hypothesis_id": f"H{i:02d}", "composition": {e: v for e, v in values.items() if v > 0}, "rationale": str(row.get("rationale", ""))})
    return out


def scores(root: Path, cycle: int) -> dict[str, dict]:
    """Classification and armour-damage evidence for each scored branch."""
    found = {}
    for branch in sorted(cycle_dir(root, cycle).glob("H*")):
        path = branch / "run" / SCORE
        if path.is_file():
            damage = branch / "run" / DAMAGE
            alloy = branch / "run" / "alloy-config" / "alloy-sro-six-element.yaml"
            if not damage.is_file() or not alloy.is_file():
                continue
            evidence = json.loads(damage.read_text())
            import yaml
            config = yaml.safe_load(alloy.read_text())
            composition = dict(zip(config["species"], config["mc_composition"], strict=True))
            if (set(evidence.get("armour_composition", {})) != set(composition) or
                any(not math.isclose(evidence["armour_composition"][element], fraction, abs_tol=1e-6)
                    for element, fraction in composition.items()) or
                any(not isinstance(evidence.get(key), (int, float)) or
                    not math.isfinite(evidence[key]) or evidence[key] < 0
                    for key in ("armour_nrt_dpa_per_fpy", "armour_nrt_dpa_per_s"))):
                continue
            found[branch.name] = {"material_classification": json.loads(path.read_text()),
                                  "armour_damage": evidence, "realized_composition": composition}
    return found


def propose(campaign_data: dict, campaign_dir: Path, count: int, history: list[dict]) -> list[dict]:
    """The hypothesis agent: Opus proposes the next cycle's compositions from every earlier cycle's scores."""
    initial = campaign_data.get("active_learning", {}).get("initial_hypotheses")
    if initial and not history:
        import yaml
        data = yaml.safe_load((campaign_dir / initial).read_text())
        return validate(data["hypotheses"], count)
    from . import llm
    reply = llm.propose_json(
        campaign_data, "hypothesis",
        "You choose the composition hypotheses of the next campaign cycle. Each hypothesis becomes a full campaign "
        "branch (spectrum, active learning, HPO, physics, kinetics, material scoring). Use the measured material "
        "scores of earlier cycles and the separate armour NRT dpa/FPY evidence: keep and refine compositions "
        "that scored well, drop ones that scored badly; NRT dpa is not a classifier risk score or surviving defects. "
        "For 20 branches propose 12 candidates with W >= 85 atomic percent, four explicitly exploratory "
        "high-solute candidates with W >= 60 atomic percent, and four controls including pure W. "
        "Keep W-free structural alloys and low-W equiatomic HEAs outside this armour ranking. "
        "Test dilute Ta/V/Cr/Ti additions first; Hf and Mo extensions need explicit activation and phase-stability caveats. "
        "Pure W is the sole permitted single-element control. "
        "Omit absent elements or give zero fractions. Prioritize fusion-oriented hypotheses while "
        "also testing clearly motivated Hf/Mo extensions. "
        "Use atomic fractions, never confuse weight percent with atomic percent. High entropy does not establish "
        "sluggish diffusion or radiation tolerance; Ta does not guarantee ductility and Ti does not guarantee W-Cr stability. "
        "Assess thermal transport, plasma erosion, hydrogen retention, helium damage, phase stability, activation "
        "and manufacturability; uncomputed properties remain not assessable. Training coverage is checkpoint-specific. "
        "Diversify the selected element subsets, not only fractions. Test one clear idea per hypothesis. "
        "Return JSON {\"hypotheses\": [{\"composition\": {element: fraction}, "
        "\"rationale\": str}], \"pillars\": [ids]}. A score marked not assessable is missing evidence, not a result.",
        json.dumps({"number_of_hypotheses": count, "allowed_elements": SPECIES, "bounds": BOUNDS,
                    "history": history}, default=str, sort_keys=True),
        campaign_dir=campaign_dir)
    rows = validate(reply.get("hypotheses"), count)
    if initial:
        import yaml
        reviewed = validate(yaml.safe_load((campaign_dir / initial).read_text())["hypotheses"], count)
        if count != 20:
            raise ValueError("the armour portfolio requires 20 hypotheses")
        rows[16:] = reviewed[16:]
        rows = validate(rows, count)
        if any(row["composition"].get("W", 0) < 0.85 for row in rows[:12]):
            raise ValueError("the first 12 armour candidates require at least 85 at% W")
        if any(row["composition"].get("W", 0) < 0.60 for row in rows[12:16]):
            raise ValueError("the four high-solute research candidates require at least 60 at% W")
    for row in rows:
        row.update(pillars=reply.get("pillars"), pillars_sha256=reply.get("_pillars_sha256"))
    return rows


def _link_shared(root: Path, branch_out: Path) -> None:
    agents = branch_out / "agents"
    agents.mkdir(parents=True, exist_ok=True)
    shared = Path(root) / "agents"
    (shared / "approvals").mkdir(parents=True, exist_ok=True)
    (shared / "ledger.jsonl").touch()
    for name in ("approvals", "ledger.jsonl", "ledger.jsonl.lock"):
        link = agents / name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(shared / name)


def start_cycle(root: Path, cycle: int, hypotheses: list[dict]) -> list[Path]:
    """Write each hypothesis branch of a cycle; returns the branch run directories."""
    cdir = cycle_dir(root, cycle)
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "hypotheses.json").write_text(json.dumps(hypotheses, indent=2, sort_keys=True) + "\n")
    runs = []
    for h in hypotheses:
        branch = cdir / h["hypothesis_id"]
        run = branch / "run"
        _link_shared(root, run)
        (branch / "hypothesis.json").write_text(json.dumps(h, indent=2, sort_keys=True) + "\n")
        runs.append(run)
    return runs


def tick_branches(campaign_yaml: Path, root: Path, cycle: int, *, max_concurrent: int, use_llm: bool) -> dict:
    """Advance every branch of a cycle by one coordinator pass, concurrently, each with its own composition."""
    branches = sorted(p for p in cycle_dir(root, cycle).glob("H*") if (p / "hypothesis.json").is_file())

    source = branches[0] / "run" if branches else None

    def one(branch: Path):
        h = json.loads((branch / "hypothesis.json").read_text())
        os.environ.setdefault("ALLOY_COMPOSITION_JSON", "")
        env = {"ALLOY_COMPOSITION_JSON": json.dumps(h["composition"], sort_keys=True), "ALLOY_ID": h["hypothesis_id"]}
        # Only composition-independent setup is shared (cycle_shared_stages); every branch runs its own AL and models.
        if branch / "run" != source:
            env["CYCLE_SHARED_SOURCE"] = str(source)
        rows = coordinator.tick(campaign_yaml, branch / "run", use_llm=use_llm, env_extra=env)
        return branch.name, {state: sum(1 for r in rows if r[1] == state) for state in {r[1] for r in rows}}

    job_ids = []
    for jobs_file in cycle_dir(root, cycle).glob("H*/run/agents/jobs.json"):
        job_ids += [j for row in json.loads(jobs_file.read_text()).values()
                    if row.get("status") == "submitted" for j in row.get("job_ids", [])]
    moved = coordinator.release_stranded_reservations(job_ids)
    if moved:
        from .events import emit
        emit(root, "reservation_released", job_ids=moved)
    coordinator.prefetch_sacct(job_ids)
    with ThreadPoolExecutor(max_workers=max(1, max_concurrent)) as pool:
        results = dict(pool.map(one, branches))
    status = {"cycle": cycle, "branches": results, "scored": sorted(scores(root, cycle))}
    write_status(root, cycle, status)
    if use_llm:
        from . import events, operations
        events.write_digest(root)
        data = coordinator.graph.load(campaign_yaml).data
        operations.review(data, root, campaign_yaml.parent)
        from . import supervisor
        supervisor.requeue_stale_pin(root, data, os.environ.get("MATSIM_AGENTS_REPO", ""))
        supervisor.remediate_runtime_failures(root, campaign_yaml.parent,
                              os.environ.get("MATSIM_AGENTS_REPO", ""))
        supervisor.remediate(data, root, campaign_yaml.parent)
        if os.environ.get("SUPERVISOR_REPAIR", "1") == "1":
            supervisor.repair(data, root, campaign_yaml.parent, campaign_yaml.parents[2])
    return status


def write_status(root: Path, cycle: int, tick: dict) -> None:
    """One campaign view per tick: every branch's stage states, jobs in flight and the shared budget."""
    from .approvals import Authority
    branches = {}
    for path in sorted(cycle_dir(root, cycle).glob("H*/run/agents/state.json")):
        stages = json.loads(path.read_text()).get("stages", {})
        branches[path.parts[-4]] = {k: v.get("state") for k, v in stages.items()}
    jobs = []
    for path in sorted(cycle_dir(root, cycle).glob("H*/run/agents/jobs.json")):
        for sid, row in json.loads(path.read_text()).items():
            if row.get("status") == "submitted":
                jobs.append({"branch": path.parts[-4], "stage": sid, "job_ids": row.get("job_ids", [])})
    out = {"cycle": cycle, "tick": tick, "branches": branches, "jobs_in_flight": jobs,
           "budget": Authority(root).status()}
    (Path(root) / "campaign-status.json").write_text(json.dumps(out, indent=2, sort_keys=True, default=str) + "\n")
    from .events import write_digest
    write_digest(root)
    try:
        from .performance import report
        report(root)
    except Exception as exc:  # noqa: BLE001 - reporting never stops the campaign
        from .events import emit
        emit(root, "performance_report_failed", error=f"{type(exc).__name__}: {exc}"[:300])


def driver_status(root: Path, max_cycles: int) -> str:
    """One line for the Slurm driver: 'complete', 'halted', or 'running' plus the states of the open cycle."""
    from .policy import HALT_STATES
    cycles = sorted(int(p.name.split("-")[1]) for p in (Path(root) / "hypotheses").glob("cycle-*"))
    if not cycles:
        return "running no-cycle"
    cycle = cycles[-1]
    states = {}
    for path in sorted(cycle_dir(root, cycle).glob("H*/run/agents/state.json")):
        stages = json.loads(path.read_text()).get("stages", {})
        states[path.parts[-4]] = {k: v.get("state") for k, v in stages.items()}
    branches = sorted(p.name for p in cycle_dir(root, cycle).glob("H*") if (p / "hypothesis.json").is_file())
    scored = set(scores(root, cycle))
    if branches and cycle >= max_cycles and scored >= set(branches):
        from .scientific_output import freeze_cycle
        freeze_cycle(root, cycle, scores(root, cycle))
        return "complete"
    # A branch with a failed stage still progresses while other stages are queued or running.
    progressing = {"planned", "awaiting_approval", "submitted", "running", "waiting_budget", "waiting_operations"}
    halted = [b for b in branches if b not in scored
              and any(s in HALT_STATES for s in states.get(b, {}).values())
              and not any(s in progressing for s in states.get(b, {}).values())]
    if branches and len(halted) == len(branches):
        return "halted " + ",".join(halted)
    summary = {b: sorted(f"{k}={v}" for k, v in states.get(b, {}).items()) for b in branches}
    active = any(s in {"submitted", "running"} for b in branches for s in states.get(b, {}).values())
    budget = any(s == "waiting_budget" for b in branches for s in states.get(b, {}).values())
    word = "running" if active else "waiting_budget" if budget else "idle"
    return f"{word} cycle={cycle} " + json.dumps(summary, sort_keys=True, separators=(",", ":"))


def advance(campaign_yaml: Path, root: Path, *, campaign_data: dict, count: int, max_concurrent: int,
            use_llm: bool, initial: list[dict] | None = None) -> dict:
    """One driver step: start cycle 1, tick the open cycle's branches, and open cycle N+1 once all are scored."""
    root = Path(root)
    cycles = sorted(int(p.name.split("-")[1]) for p in (root / "hypotheses").glob("cycle-*")) if (
        root / "hypotheses").is_dir() else []
    if not cycles:
        hyps = initial if initial is not None else propose(campaign_data, campaign_yaml.parent, count, [])
        start_cycle(root, 1, hyps)
        cycles = [1]
    cycle = cycles[-1]
    max_cycles = int(campaign_data["active_learning"]["max_hypothesis_cycles"])
    if max_cycles < 1 or cycle > max_cycles:
        raise ValueError(f"hypothesis cycle {cycle} exceeds configured limit {max_cycles}")
    status = tick_branches(campaign_yaml, root, cycle, max_concurrent=max_concurrent, use_llm=use_llm)
    n_branches = len(list(cycle_dir(root, cycle).glob("H*")))
    if len(status["scored"]) == n_branches and n_branches and cycle < max_cycles:
        configured = {row["id"] for row in campaign_data.get("stages", [])}
        if "pooled_qualification" in configured:
            state_path = cycle_dir(root, cycle) / "H00" / "run" / "agents" / "state.json"
            states = json.loads(state_path.read_text()).get("stages", {}) if state_path.is_file() else {}
            pooled_state = states.get("pooled_qualification", {}).get("state", "pending")
            from .policy import HALT_STATES
            base_state = states.get("pooled_base_model", {}).get("state", "pending")
            if pooled_state != "done" and pooled_state not in HALT_STATES and base_state not in HALT_STATES:
                status["waiting_for_pooled_model"] = pooled_state
                return status
            from . import pool
            pooled = pool.freeze(root, cycle)
        from .scientific_output import freeze_cycle
        status["scientific_output_manifest"] = str(freeze_cycle(root, cycle, scores(root, cycle)))
        history = [{"cycle": c, "hypotheses": json.loads((cycle_dir(root, c) / "hypotheses.json").read_text()),
                    "scores": scores(root, c)} for c in cycles]
        start_cycle(root, cycle + 1, propose(campaign_data, campaign_yaml.parent, count, history))
        state_path = cycle_dir(root, cycle + 1) / "H00" / "run" / "agents" / "state.json"
        if state_path.is_file():
            state_data = json.loads(state_path.read_text())
            for sid in ("pooled_base_model", "pooled_qualification"):
                state_data["stages"].pop(sid, None)
            tmp_state = state_path.with_suffix(".tmp")
            tmp_state.write_text(json.dumps(state_data, indent=2, sort_keys=True) + "\n")
            os.replace(tmp_state, state_path)
        status["opened_cycle"] = cycle + 1
        if "pooled_qualification" in configured:
            status["pooled_labels"] = {"path": str(cycle_dir(root, cycle) / "pooled-labels/pool.json"),
                                       "frames": pooled["frames"], "sha256": pooled["sha256"]}
    elif len(status["scored"]) == n_branches and n_branches:
        from .scientific_output import freeze_cycle
        status["scientific_output_manifest"] = str(freeze_cycle(root, cycle, scores(root, cycle)))
        status["complete"] = True
    return status
