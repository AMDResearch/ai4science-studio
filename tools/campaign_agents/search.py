"""Bounded search over a declared space: shared by the HPO and SCF-tuning agents.

A space file lists each knob (log/linear float, int, or choice) with bounds and a source note. Proposals from the LLM
are clamped to the bounds, rejected if they name a knob outside the space or a fixed setting (policy.FORBIDDEN_KEYS),
and de-duplicated against earlier trials. Without an LLM (or when it fails) a seeded space-filling batch is used.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import policy
from .jsonl import append_jsonl, read_jsonl


@dataclass
class Knob:
    name: str
    kind: str  # log | float | int | choice
    low: float | None = None
    high: float | None = None
    choices: list | None = None
    default: object = None

    def clamp(self, value):
        if self.kind == "choice":
            if value not in self.choices:
                raise ValueError(f"{self.name}={value!r} is not one of {self.choices}")
            return value
        v = float(value)
        v = min(max(v, self.low), self.high)
        return int(round(v)) if self.kind == "int" else float(f"{v:.6g}")

    def sample(self, u: float):
        if self.kind == "choice":
            return self.choices[min(int(u * len(self.choices)), len(self.choices) - 1)]
        if self.kind == "log":
            return self.clamp(math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low))))
        return self.clamp(self.low + u * (self.high - self.low))


@dataclass
class Space:
    knobs: dict[str, Knob]
    fixed: dict
    raw: dict

    def default(self) -> dict:
        return {k.name: k.default for k in self.knobs.values()}

    def validate(self, proposal: dict) -> dict:
        problems = policy.check_proposal_keys(proposal, self.knobs)
        if problems:
            raise ValueError("; ".join(problems))
        return {name: self.knobs[name].clamp(value) for name, value in proposal.items()} | {
            name: knob.default for name, knob in self.knobs.items() if name not in proposal
        }

    def space_filling(self, n: int, seed: int) -> list[dict]:
        """Latin hypercube: one point per stratum of every knob."""
        rng = random.Random(seed)
        columns = {}
        for name, knob in self.knobs.items():
            strata = [(i + rng.random()) / n for i in range(n)]
            rng.shuffle(strata)
            columns[name] = [knob.sample(u) for u in strata]
        return [{name: columns[name][i] for name in self.knobs} for i in range(n)]


def load_space(path: str | Path) -> Space:
    data = yaml.safe_load(Path(path).read_text())
    knobs = {}
    for name, spec in (data.get("search") or {}).items():
        if name.lower() in policy.FORBIDDEN_KEYS:
            raise ValueError(f"{path}: {name} is a fixed setting and cannot be searched")
        knob = Knob(name=name, kind=spec["kind"], low=spec.get("low"), high=spec.get("high"),
                    choices=spec.get("choices"), default=spec.get("default"))
        if knob.kind != "choice" and not (knob.low is not None and knob.high is not None and knob.low < knob.high):
            raise ValueError(f"{path}: {name} needs low < high")
        if knob.kind == "log" and knob.low <= 0:
            raise ValueError(f"{path}: {name} is log-scaled and needs low > 0")
        knob.default = knob.clamp(knob.default) if knob.default is not None else knob.sample(0.5)
        knobs[name] = knob
    fixed = data.get("fixed") or {}
    for name in fixed:
        if name in knobs:
            raise ValueError(f"{path}: {name} is both fixed and searched")
    return Space(knobs=knobs, fixed=fixed, raw=data)


class Trials:
    """Append-only trial log (trials.jsonl): config, status, metrics, job id, proposer and its reason."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def all(self) -> list[dict]:
        rows = {}
        for row in read_jsonl(self.path):
            rows[row["trial"]] = {**rows.get(row["trial"], {}), **row}
        return list(rows.values())

    def add(self, row: dict) -> None:
        append_jsonl(self.path, row)

    def next_id(self) -> int:
        return 1 + max((r["trial"] for r in self.all()), default=-1)

    def seen(self, config: dict) -> bool:
        key = json.dumps(config, sort_keys=True)
        return any(json.dumps(r["config"], sort_keys=True) == key for r in self.all())


def trial_table(trials: Trials) -> list[dict]:
    """What the model sees of earlier trials: settings, status and numeric measurements only.

    No earlier LLM reasoning, no free text (P1, P3): the model judges measurements, not its own past arguments."""
    rows = []
    for r in trials.all():
        metrics = {k: v for k, v in (r.get("metrics") or {}).items()
                   if isinstance(v, (int, float, bool)) and not isinstance(v, str)}
        rows.append({"trial": r.get("trial"), "config": r.get("config"), "seed": r.get("seed", 0),
                     "status": r.get("status"), "metrics": metrics})
    return rows


def llm_batch(space: Space, trials: Trials, *, campaign_data: dict, role: str, objective: str, n: int,
              agent: dict | None = None, exclude: list[dict] | None = None,
              earlier: list[dict] | None = None) -> list[dict]:
    """Ask the role's model for up to n configs; every one is validated. Returns (config, reason) dicts."""
    from . import llm

    table = trial_table(trials)
    system = (
        "You propose the next batch of a bounded search. Reply with one JSON object "
        '{"proposals": [{"config": {...}, "reason": "..."}]}. Use only the knobs listed, inside their bounds. '
        "Never propose fixed settings. Prefer configurations that test a clear hypothesis from the results."
    )
    payload = {"objective": objective, "knobs": space.raw.get("search"), "fixed": space.fixed,
               "trials_so_far": table, "batch_size": n}
    if earlier:
        payload["trials_in_earlier_cycles"] = earlier  # other composition possible: weigh, do not copy
    if agent:
        payload["agent"] = agent
        payload["already_proposed_by_other_agents"] = exclude or []
    user = json.dumps(payload, default=str)
    reply = llm.propose_json(campaign_data, role, system, user)
    out = []
    taken = [e for e in (exclude or [])]
    for p in reply.get("proposals", [])[:n]:
        try:
            cfg = space.validate(p.get("config", {}))
        except ValueError as exc:
            out.append({"rejected": f"{exc} (P2: fixed settings never change)", "reason": p.get("reason", "")})
            continue
        if not trials.seen(cfg) and cfg not in [o.get("config") for o in out] and cfg not in taken:
            out.append({"config": cfg, "reason": str(p.get("reason", ""))[:500],
                        "agent": (agent or {}).get("agent_id"),
                        "pillars": reply.get("pillars"), "pillars_sha256": reply.get("_pillars_sha256")})
    return out
