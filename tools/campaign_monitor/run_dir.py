"""Studio run dir bridge: write agents.jsonl from events, import telemetry/<jobid>/*.jsonl, and post the agent overview with stage outcomes."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from ai4s_agents import EVENT_SCHEMA as SCHEMA
from ai4s_agents import WHERES, overview, slurm

FMT = overview.UTC_FMT
ROW_KEYS = ("agent_id", "type", "state", "stage_id", "intent", "waiting_on", "parent_id")


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime(FMT)


def epoch(text):
    return datetime.strptime(text, FMT).replace(tzinfo=timezone.utc).timestamp()


def monitor_placement(env=None):
    """Where the monitor process itself runs: lux_compute inside a Slurm allocation, else login. AI4S_MONITOR_WHERE (login|lux_compute|lux_k8s)
    overrides the guess, AI4S_MONITOR_HOST names the host (default: this machine's hostname)."""
    env = os.environ if env is None else env
    where = env.get("AI4S_MONITOR_WHERE") or ("lux_compute" if env.get("SLURM_JOB_ID") else "login")
    if where not in WHERES:
        raise ValueError(f"AI4S_MONITOR_WHERE={where!r}: expected one of {', '.join(WHERES)}")
    return {"where": where, "host": env.get("AI4S_MONITOR_HOST") or socket.gethostname(), "slurm_jobid": env.get("SLURM_JOB_ID") if where == "lux_compute" else None}


def event_where(ev):
    """Placement of whatever sent an event. An explicit `where` (envelope or data) wins; else a Slurm job id means the agent runs in that
    allocation (lux_compute) and `job` of `local`/missing means it was started by hand outside Slurm (login)."""
    where = ev.get("where") or (ev.get("data") or {}).get("where")
    if where in WHERES:
        return where
    job = ev.get("job")
    return "lux_compute" if job and job != "local" else "login"


class AgentsWriter:
    """Turns monitor events into `ai4s-agent-event/1` lines (origin `observed`: derived from events, never declared in campaign.yaml);
    the latest line per agent_id is that agent's state."""

    def __init__(self, run_dir, site=None, heartbeat_s=30, monitor=None):
        self.path = Path(run_dir) / "agents.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.site, self.heartbeat_s = site, heartbeat_s
        self.agents = {}
        self.written = {}
        self.tasks = {}
        self.bad = {}
        self.sched = None
        self.monitor = monitor or monitor_placement()

    def _agent(self, ev, name, kind, where=None, **fields):
        stage = ev.get("stage")
        aid = f"{name}@{stage}" if stage else name
        if aid not in self.agents:
            job = ev.get("job")
            placement = {"site": self.site, "where": where or event_where(ev), "slurm_jobid": job if job not in (None, "local") else None}
            self.agents[aid] = {"schema": SCHEMA, "agent_id": aid, "campaign": ev["campaign"], "stage_id": stage, "origin": "observed", "type": kind,
                                "state": "not-started", "placement": placement}
        self.agents[aid].update(fields)
        return self.agents[aid]

    def _held(self, requester):
        """GPUs and nodes currently held by one agent's running tasks."""
        parts = [p for t in self.tasks.values() if t["who"] == requester for p in t.get("place", [])]
        return sum(len(p["gpus"]) for p in parts), len({p["node"] for p in parts})

    def handle(self, ev, write=True):
        if ev["source"] == "ai4s-telemetry":
            return
        kind, d, ts = ev["kind"], ev["data"], ev["ts"]
        touched = []
        if not self.agents:
            a = self._agent(ev, "campaign-monitor", "monitor", where=self.monitor["where"], state="running", start=iso(ts), authority="read-only", intent="Records agent, task and health events and serves the live dashboard")
            a["placement"].update(host=self.monitor.get("host"), slurm_jobid=self.monitor.get("slurm_jobid"))
            touched.append(a)
        if kind == "agent.registered":
            if d.get("role") == "workflow":
                touched.append(self._agent(ev, d["agent"], "science", intent=(d.get("description") or "")[:160]))
            elif d["agent"] == "scheduler":
                self.sched = self._agent(ev, d["agent"], "infra", state="running", start=iso(ts), intent="Resolves the resource plan into pools and places task requests")
                touched.append(self.sched)
            else:
                touched.append(self._agent(ev, d["agent"], "infra", state="running", start=iso(ts), intent=(d.get("description") or f"{d['agent']} service")[:160]))
        elif kind == "node.registered":
            a = self._agent(ev, f"infra/{d['node']}", "infra", where="lux_compute", state="running", start=iso(ts), parent_id=self.sched and self.sched["agent_id"], intent="Node health checks and GPU-pinned task launch")
            a["placement"].update(host=d["node"], nodes=1, gpus=d["gpus"])
            touched.append(a)
        elif kind == "node.health":
            failed = ", ".join(c[0] for c in d.get("checks", []) if not c[1])
            touched.append(self._agent(ev, f"infra/{d['node']}", "infra", state="running" if d["healthy"] else "blocked", waiting_on=None if d["healthy"] else f"failed health check: {failed}"))
        elif kind == "gpu.health" and d["healthy"] is not None:
            bad = self.bad.setdefault(d["node"], set())
            (bad.discard if d["healthy"] else bad.add)(d["gpu"])
            out = f"; out of service: GPU {', '.join(map(str, sorted(bad)))}" if bad else ""
            touched.append(self._agent(ev, f"infra/{d['node']}", "infra", intent=f"Node task launch and one health agent per GPU{out}"))
        elif kind in ("agent.step.start", "agent.step.end", "agent.reasoning", "agent.note"):
            a = self._agent(ev, d["agent"], "science", state="running", last_heartbeat=iso(ts))
            a.setdefault("start", iso(ts))
            touched.append(a)
        elif kind == "task.requested":
            self.tasks[d["task"]] = {"who": d["requester"]}
        elif kind in ("task.started", "task.finished") and d["task"] in self.tasks:
            t = self.tasks[d["task"]] if kind == "task.started" else self.tasks.pop(d["task"])
            t["place"] = d.get("placement", [])
            aid = next((i for i in self.agents if i.split("@")[0] == t["who"]), None)
            if aid:
                gpus, nodes = self._held(t["who"])
                self.agents[aid]["placement"].update(gpus=gpus, nodes=nodes)
                self.agents[aid]["last_heartbeat"] = iso(ts)
                touched.append(self.agents[aid])
        elif kind == "run.state" and d.get("state") != "running":
            for a in self.agents.values():
                if a["type"] == "science" and a["state"] == "running":
                    a.update(state="done" if d.get("state") == "complete" else "failed", end=iso(ts))
                    touched.append(a)
        elif kind == "campaign.end":
            for a in self.agents.values():
                if a["state"] in ("running", "blocked"):
                    a.update(state="done" if d.get("status") == "ok" else "failed", end=iso(ts))
                    touched.append(a)
        lines = []
        for a in touched if write else []:
            key = (a["state"], a.get("waiting_on"), a.get("intent") if a["type"] == "infra" else None)
            last = self.written.get(a["agent_id"])
            if last and last[0] == key and ts - last[1] < self.heartbeat_s:
                continue
            self.written[a["agent_id"]] = (key, ts)
            lines.append(json.dumps(dict(a, ts=iso(ts)), separators=(",", ":")))
        if lines:
            with open(self.path, "a") as fh:
                fh.write("\n".join(lines) + "\n")


class TelemetryImporter(threading.Thread):
    """Follows <run_dir>/telemetry/<jobid>/{events,heartbeat}.jsonl and replays new lines as monitor events."""

    def __init__(self, run_dir, campaign, store, period=2.0):
        super().__init__(daemon=True)
        self.root, self.campaign, self.store, self.period = Path(run_dir) / "telemetry", campaign, store, period
        self.state_file = store.root / campaign / "telemetry-offsets.json"
        self.offsets = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}

    @staticmethod
    def convert(e):
        kind = e.get("event")
        extra = {k: v for k, v in e.items() if k not in ("event", "ts", "slurm_jobid", "stage_id", "source", "step", "phase")}
        if kind == "mark" and e.get("phase") in ("start", "end"):
            detail = ", ".join(f"{k}={v}" for k, v in extra.items())
            return f"workflow.phase.{e['phase']}", {"phase": e.get("step"), "detail": detail, "status": "ok"}
        if kind == "verify":
            return "omnistat.status", {"server": True, "expected": e.get("expected"), "gpu_nodes": e.get("gpu_nodes") or 0, "label_nodes": e.get("label_nodes") or 0}
        if kind in ("start", "end", "mark", "heartbeat"):
            return f"job.{kind}", dict(extra, telemetry=e.get("source"), step=e.get("step"))
        return None, None

    def poll(self):
        batch = []
        for path in sorted(self.root.glob("[0-9]*/*.jsonl")):
            if path.name not in ("events.jsonl", "heartbeat.jsonl"):
                continue
            key = f"{path.parent.name}/{path.name}"
            with open(path, "rb") as fh:
                fh.seek(self.offsets.get(key, 0))
                chunk = fh.read()
            done = chunk.rfind(b"\n") + 1
            self.offsets[key] = self.offsets.get(key, 0) + done
            for line in chunk[:done].decode("utf-8", "replace").splitlines():
                try:
                    e = json.loads(line)
                    kind, data = self.convert(e)
                    if kind:
                        batch.append({"campaign": self.campaign, "ts": epoch(e["ts"]), "source": "ai4s-telemetry", "kind": kind, "job": str(e.get("slurm_jobid")), "stage": e.get("stage_id"), "data": data})
                except (ValueError, KeyError, AttributeError):
                    continue
        if batch:
            self.store.append(batch)
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(json.dumps(self.offsets))

    def run(self):
        while True:
            try:
                self.poll()
            except OSError as e:
                print(f"telemetry import: {e}", flush=True)
            time.sleep(self.period)


class OverviewPoller(threading.Thread):
    """Posts the agent overview (stage graph, node-hours, outcome.json counts per stage) as `studio.overview` whenever it changes."""

    def __init__(self, campaign_yaml, run_dir, campaign, store, period=30.0, refresh=600.0, use_slurm=True):
        super().__init__(daemon=True)
        self.campaign_yaml, self.run_dir, self.campaign, self.store = Path(campaign_yaml), Path(run_dir), campaign, store
        self.period, self.refresh, self.use_slurm = period, refresh, use_slurm
        self.last, self.sent = None, 0.0

    def snapshot(self, jobs=None, now=None):
        problems = []
        if jobs is None and self.use_slurm:
            jobs, problems = slurm.fetch(os.environ.get("USER") or "unknown")
        ov = overview.build(self.campaign_yaml, jobs=jobs or [], run_dir=self.run_dir, now=now, slurm_problems=problems if self.use_slurm else None)
        outcomes = {}
        for r in ov["rows"]:
            n = r["science"].get("n_outcomes")
            if r["origin"] == "stage-job" and n:
                o = outcomes.setdefault(r["stage_id"], {"n": 0, "converged": 0})
                # Every job row of a stage carries the same stage-level counts.
                o["n"], o["converged"] = max(o["n"], n), max(o["converged"], r["science"].get("n_converged") or 0)
        rows = [{k: r.get(k) for k in ROW_KEYS} | {"where": r["placement"].get("where")} for r in ov["rows"]]
        stages = [s | {"outcomes": outcomes.get(s["id"])} for s in ov["stages"]]
        return {"engine_commit": ov["engine_commit"], "summary": overview.summarize(ov["rows"]), "burn": ov["burn"], "stages": stages,
                "edges": ov["edges"], "problems": ov["problems"], "rows": rows}

    def poll(self, jobs=None, now=None):
        data = self.snapshot(jobs, now)
        state = {k: v for k, v in data.items() if k != "burn"}
        digest = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        if digest == self.last and time.time() - self.sent < self.refresh:
            return False
        self.last, self.sent = digest, time.time()
        self.store.append([{"campaign": self.campaign, "ts": time.time(), "source": "studio-overview", "kind": "studio.overview", "data": data}])
        return True

    def run(self):
        while True:
            try:
                self.poll()
            except (OSError, KeyError, ValueError) as e:
                print(f"overview poll: {e}", flush=True)
            time.sleep(self.period)
