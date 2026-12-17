"""Stage graph from campaign.yaml: prerequisites, the qualified-model rule and optional stages."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Stages that run the campaign MLIP read OUTPUT_DIR/current-model.env and need a model qualified by stage 12.
QUALIFIED_MODEL_STAGE = "mlip_qualification"


@dataclass
class Stage:
    id: str
    script: str | None
    compute: bool
    needs_approval: bool
    optional: bool
    uses: list[str]
    requires_flag: str | None
    blocked: str | None
    outside_envelope: bool = False
    node_hours: float | None = None
    prereqs: set[str] = field(default_factory=set)
    raw: dict = field(default_factory=dict)


@dataclass
class Campaign:
    path: Path
    name: str
    data: dict
    stages: dict[str, Stage]
    order: list[str]

    def flag(self, dotted: str) -> bool:
        node = self.data
        for part in dotted.split("."):
            node = node.get(part, {}) if isinstance(node, dict) else {}
        return node is True


def load(path: str | Path) -> Campaign:
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    if isinstance(data.get("agents"), dict):
        raise ValueError(f"{path}: "+'top-level `agents` is now the list of declared agents; the campaign_agents driver settings (admission, cycle_shared_stages, resubmit_states, max_resubmits, mlip_stage_job, max_concurrent_per_task) moved into `execution_policy`'+"; move the keys there")
    data["_campaign_dir"] = str(path.resolve().parent)  # llm.propose_json reads the campaign pillars from here
    stages: dict[str, Stage] = {}
    order = []
    for s in data.get("stages", []):
        stages[s["id"]] = Stage(
            id=s["id"],
            script=s.get("script"),
            compute=bool(s.get("compute", False)),
            needs_approval=bool(s.get("needs_approval", False)),
            optional=bool(s.get("optional", False)),
            uses=list(s.get("uses") or []),
            requires_flag=s.get("requires_flag"),
            blocked=s.get("blocked"),
            outside_envelope=bool(s.get("outside_envelope", False)),
            node_hours=float(s["node_hours"]) if s.get("node_hours") is not None else None,
            raw=s,
        )
        order.append(s["id"])
    for s in data.get("stages", []):
        for nxt in s.get("required_for_next") or []:
            if nxt not in stages:
                raise ValueError(f"{path}: stage {s['id']} names unknown next stage {nxt}")
            stages[nxt].prereqs.add(s["id"])
    if QUALIFIED_MODEL_STAGE in stages:
        feeding = _upstream(stages, QUALIFIED_MODEL_STAGE)
        for st in stages.values():
            # Every MLIP stage that does not feed the gate runs the qualified model, declared or not.
            if "mlip" in st.uses and st.id != QUALIFIED_MODEL_STAGE and st.id not in feeding:
                st.prereqs.add(QUALIFIED_MODEL_STAGE)
    _check_acyclic(stages)
    return Campaign(path=path, name=data.get("name", path.parent.name), data=data, stages=stages, order=order)


def _upstream(stages: dict[str, Stage], sid: str) -> set[str]:
    seen, todo = set(), [sid]
    while todo:
        for p in stages[todo.pop()].prereqs:
            if p not in seen:
                seen.add(p)
                todo.append(p)
    return seen


def _check_acyclic(stages: dict[str, Stage]) -> None:
    state: dict[str, int] = {}

    def visit(sid: str, trail: list[str]) -> None:
        if state.get(sid) == 1:
            raise ValueError("stage cycle: " + " -> ".join(trail + [sid]))
        if state.get(sid) == 2:
            return
        state[sid] = 1
        for p in stages[sid].prereqs:
            visit(p, trail + [sid])
        state[sid] = 2

    for sid in stages:
        visit(sid, [])
