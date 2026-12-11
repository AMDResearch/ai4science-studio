"""Per-agent, per-cycle decision records: OUTPUT_DIR/agents/logs/<agent>/cycle-<NNN>[-<label>]/.

Each decision is one traceable record (schema decision-record/1), written to:
  records/<record_id>.json   the full record
  log.jsonl                  the same records, one per line, append-only
  log.txt                    a readable rendering, sectioned like the record
  inputs.sha256              hashes of every file the decision read
  INDEX.json                 the cycle's records in order (id, subject, decision, sha256)

Record sections:
  identity     record_id, agent, cycle, subject, timestamp, previous record of this agent (hash chain)
  provenance   campaign, Studio commit, engine pin, user, host, pillars sha256, config files with their sha256
  monitors     what the agent watches
  inputs       files the decision read: path, size, mtime, sha256 (or "missing")
  observations the measured facts that bear on the decision
  rules        the criteria applied: name, threshold, observed value, passed
  decision     the outcome, its reason, the alternatives considered, the pillars it relies on
  actions      what was written or submitted because of the decision
Each record holds the sha256 of the previous record of the same agent, so a removed or edited record breaks the chain
(verify_chain).
"""
from __future__ import annotations

import datetime as dt
import getpass
import hashlib
import json
import re
import socket
import subprocess
import uuid
from functools import lru_cache
from pathlib import Path

SCHEMA = "decision-record/1"
RE_CYCLE = re.compile(r"^cycle-(\d+)")
STUDIO = Path(__file__).resolve().parents[2]
CAMPAIGN = STUDIO / "campaigns" / "w-alloy-lux"


def sha256_file(path: Path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=None)
def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(STUDIO), *args], capture_output=True, text=True, timeout=10,
                              check=True).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _provenance(campaign_dir: Path) -> dict:
    import yaml

    campaign_yaml = campaign_dir / "campaign.yaml"
    data = yaml.safe_load(campaign_yaml.read_text()) if campaign_yaml.is_file() else {}
    configs = {p.name: sha256_file(p) for p in sorted((campaign_dir / "config").glob("*.yaml"))}
    tracked = campaign_dir.resolve().is_relative_to(STUDIO)
    dirty = _git("status", "--porcelain", "--", str(campaign_dir.resolve().relative_to(STUDIO)),
                 "tools/campaign_agents") if tracked else None
    return {
        "campaign": data.get("name"),
        "campaign_yaml_sha256": sha256_file(campaign_yaml),
        "studio_commit": _git("rev-parse", "HEAD") if tracked else None,
        "studio_uncommitted_changes": bool(dirty),
        "engine_repo": (data.get("engine") or {}).get("repo"),
        "engine_commit": (data.get("engine") or {}).get("commit"),
        "pillars_sha256": configs.get("agent-pillars.yaml"),
        "config_sha256": configs,
        "user": getpass.getuser(),
        "host": socket.gethostname(),
    }


def _inputs(paths) -> list[dict]:
    out = []
    for p in paths or []:
        p = Path(p)
        if p.is_file():
            st = p.stat()
            out.append({"path": str(p), "size": st.st_size,
                        "mtime": dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc).isoformat(timespec="seconds"),
                        "sha256": sha256_file(p)})
        elif p.is_dir():
            out.append({"path": str(p), "kind": "directory", "entries": sum(1 for _ in p.iterdir())})
        else:
            out.append({"path": str(p), "sha256": "missing"})
    return out


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=str))


class AgentLog:
    def __init__(self, output_dir: Path, agent: str, monitors: list[str], campaign_dir: Path | None = None):
        self.agent = agent
        self.monitors = list(monitors)
        self.output_dir = Path(output_dir)
        self.root = self.output_dir / "agents" / "logs" / agent
        self.campaign_dir = Path(campaign_dir or CAMPAIGN)

    def cycles(self) -> list[int]:
        if not self.root.is_dir():
            return []
        return sorted({int(m.group(1)) for p in self.root.iterdir() if p.is_dir() and (m := RE_CYCLE.match(p.name))})

    def next_cycle(self) -> int:
        return 1 + max(self.cycles(), default=0)

    def cycle_dir(self, cycle: int, label: str | None = None) -> Path:
        return self.root / (f"cycle-{cycle:03d}" + (f"-{label}" if label else ""))

    def _last(self) -> dict | None:
        p = self.root / "chain.json"
        return json.loads(p.read_text()) if p.is_file() else None

    def write(self, cycle: int, *, observations: dict, decision: str, reason: str, label: str | None = None,
              subject: str | None = None, rules: list[dict] | None = None, alternatives: list[str] | None = None,
              inputs: list | None = None, actions: list[str] | None = None, pillars: list[str] | None = None) -> Path:
        """Write one decision record.

        rules: [{"rule": name, "threshold": ..., "observed": ..., "passed": bool}] applied to reach the decision.
        alternatives: the other decisions that were possible. inputs: files the decision read (hashed here).
        actions: what was written or submitted. pillars: agent-pillars.yaml ids the decision relies on."""
        d = self.cycle_dir(cycle, label)
        (d / "records").mkdir(parents=True, exist_ok=True)
        now = dt.datetime.now(dt.timezone.utc)
        prev = self._last()
        record = _jsonable({
            "schema": SCHEMA,
            "identity": {"record_id": f"{self.agent}-c{cycle:03d}-{now:%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}",
                         "agent": self.agent, "cycle": cycle, "label": label, "subject": subject,
                         "at": now.isoformat(timespec="microseconds"),
                         "previous_record": prev and prev["record_id"],
                         "previous_record_sha256": prev and prev["sha256"]},
            "provenance": _provenance(self.campaign_dir),
            "monitors": self.monitors,
            "inputs": _inputs(inputs),
            "observations": observations,
            "rules": list(rules or []),
            "decision": {"outcome": decision, "reason": reason, "alternatives": list(alternatives or []),
                         "pillars": list(pillars or [])},
            "actions": list(actions or []),
        })
        digest = hashlib.sha256(_canonical(record).encode()).hexdigest()
        full = {**record, "sha256": digest}
        rid = record["identity"]["record_id"]
        (d / "records" / f"{rid}.json").write_text(json.dumps(full, indent=2, sort_keys=True) + "\n")
        with (d / "log.jsonl").open("a") as fh:
            fh.write(json.dumps(full, sort_keys=True) + "\n")
        with (d / "log.txt").open("a") as fh:
            fh.write(_render(record, digest))
        with (d / "inputs.sha256").open("a") as fh:
            for i in record["inputs"]:
                if i.get("sha256") and i["sha256"] != "missing":
                    fh.write(f"{i['sha256']}  {i['path']}  # {rid}\n")
        index = json.loads((d / "INDEX.json").read_text()) if (d / "INDEX.json").is_file() else []
        index.append({"record_id": rid, "at": record["identity"]["at"], "subject": subject, "decision": decision,
                      "sha256": digest})
        (d / "INDEX.json").write_text(json.dumps(index, indent=2) + "\n")
        (self.root / "chain.json").write_text(json.dumps({"record_id": rid, "sha256": digest}) + "\n")
        return d

    def entries(self, cycle: int, label: str | None = None) -> list[dict]:
        p = self.cycle_dir(cycle, label) / "log.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []


def _render(r: dict, digest: str) -> str:
    i, p, dcs = r["identity"], r["provenance"], r["decision"]
    lines = [f"=== {i['record_id']} ===",
             f"agent {i['agent']}  cycle {i['cycle']}" + (f"  [{i['label']}]" if i["label"] else "")
             + (f"  subject: {i['subject']}" if i["subject"] else ""),
             f"at {i['at']}  record sha256 {digest}",
             f"previous record {i['previous_record'] or '(first)'}",
             "PROVENANCE",
             f"  campaign {p['campaign']}  studio {p['studio_commit'] or '?'}"
             + ("  (uncommitted changes)" if p["studio_uncommitted_changes"] else ""),
             f"  engine {p['engine_repo']}@{p['engine_commit']}",
             f"  pillars sha256 {p['pillars_sha256']}  user {p['user']}@{p['host']}",
             "MONITORS"] + [f"  - {m}" for m in r["monitors"]]
    lines.append("INPUTS")
    lines += [f"  - {x['path']}  " + (f"sha256 {x['sha256']}" if "sha256" in x else
                                      f"directory, {x.get('entries')} entries") for x in r["inputs"]] \
        or ["  (none recorded)"]
    lines.append("OBSERVATIONS")
    lines += [f"  {k}: {json.dumps(v, sort_keys=True)}" for k, v in r["observations"].items()] or ["  (none)"]
    lines.append("RULES APPLIED")
    lines += [f"  [{'PASS' if x.get('passed') else 'FAIL'}] {x['rule']}: observed {x.get('observed')} "
              f"vs {x.get('threshold')}" for x in r["rules"]] or ["  (none)"]
    lines += ["DECISION", f"  outcome: {dcs['outcome']}", f"  reason: {dcs['reason']}"]
    if dcs["alternatives"]:
        lines.append(f"  alternatives considered: {', '.join(dcs['alternatives'])}")
    if dcs["pillars"]:
        lines.append(f"  pillars: {', '.join(dcs['pillars'])}")
    lines.append("ACTIONS")
    lines += [f"  - {a}" for a in r["actions"]] or ["  (none)"]
    return "\n".join(lines) + "\n\n"


def verify_chain(output_dir: Path, agent: str) -> tuple[bool, str]:
    """Check every record of an agent: its sha256 matches its content and it points at the previous record."""
    root = Path(output_dir) / "agents" / "logs" / agent
    recs = []
    for f in sorted(root.glob("cycle-*/log.jsonl")):
        recs += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    by_id = {r["identity"]["record_id"]: r for r in recs}
    for r in recs:
        body = {k: v for k, v in r.items() if k != "sha256"}
        if hashlib.sha256(_canonical(body).encode()).hexdigest() != r["sha256"]:
            return False, f"{r['identity']['record_id']}: content does not match its sha256"
        prev = r["identity"]["previous_record"]
        if prev is not None and (prev not in by_id or by_id[prev]["sha256"] != r["identity"]["previous_record_sha256"]):
            return False, f"{r['identity']['record_id']}: previous record {prev} is missing or changed"
    linked = {r["identity"]["previous_record"] for r in recs}
    heads = [r for r in recs if r["identity"]["record_id"] not in linked]
    if len(heads) > 1:
        return False, f"{agent}: the chain forks ({len(heads)} records have no successor)"
    return True, f"{agent}: {len(recs)} records, chain intact"
