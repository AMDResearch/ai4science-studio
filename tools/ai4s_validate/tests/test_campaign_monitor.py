"""Campaign monitor (tools/campaign_monitor): store, HTTP API, run-dir bridge, launcher pass-through. Loopback only, no cluster."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from jsonschema import Draft202012Validator

from ai4s_agents import overview, runs, slurm
from ai4s_validate.discover import repo_root_from
from campaign_monitor import TOKEN_HEADER
from campaign_monitor.omnistat import OmnistatSampler
from campaign_monitor.run_dir import AgentsWriter, OverviewPoller, TelemetryImporter
from campaign_monitor.server import serve
from campaign_monitor.store import Store

REAL = repo_root_from()
FIX = Path(__file__).parent / "fixtures" / "agents"
CAMPAIGN = REAL / "campaigns/w-alloy-lux/campaign.yaml"
NOW = datetime(2026, 12, 7, 11, 30, 0, tzinfo=timezone.utc)
EVENT = Draft202012Validator(json.loads((REAL / "schemas/campaign-event.schema.json").read_text()))
AGENT_EVENT = Draft202012Validator(json.loads((REAL / "schemas/agents-event.schema.json").read_text()))


def ev(kind: str, ts: float = 1.0, source: str = "workflow", **data: object) -> dict:
    return {"campaign": "c1", "ts": ts, "source": source, "kind": kind, "job": "900002", "stage": "defect_migration", "data": data}


# What an engine run with MATSIM_MONITOR_URL set posts (matsim-agents docs/campaign-monitor.md).
ENGINE_RUN = [
    ev("run.state", 10, run_id="objective-1", run_kind="objective", state="running", blockers=0, failed=False),
    ev("agent.step.start", 11, "planner", agent="planner", step="planner", superstep=1),
    ev("agent.reasoning", 12, "planner", agent="planner", step="planner", text="plan", tokens_in=10, tokens_out=5, seconds=0.4),
    ev("agent.step.end", 13, "planner", agent="planner", step="planner", status="ok", error=None),
    ev("workflow.phase.start", 14, phase="dft", iteration=0),
    ev("workflow.phase.end", 15, phase="dft", status="ok"),
    ev("run.state", 16, run_id="objective-1", run_kind="objective", state="complete", blockers=0, failed=False),
]


class Tmp(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ai4s-monitor-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


class StoreTests(Tmp):
    def test_engine_events_match_the_schema(self) -> None:
        for e in ENGINE_RUN:
            self.assertEqual([x.message for x in EVENT.iter_errors(e)], [], e["kind"])

    def test_append_numbers_events_and_survives_a_restart(self) -> None:
        store = Store(self.tmp)
        self.assertEqual(store.append(ENGINE_RUN[:3]), (3, []))
        self.assertEqual(store.append(ENGINE_RUN[3:]), (4, []))
        again = Store(self.tmp)
        self.assertEqual([e["seq"] for e in again.after("c1", 0)], list(range(1, 8)))
        self.assertEqual([e["kind"] for e in again.after("c1", 5)], ["workflow.phase.end", "run.state"])
        self.assertEqual(again.campaigns(), [{"name": "c1", "events": 7, "first_ts": 10, "last_ts": 16}])

    def test_bad_events_are_refused_and_nothing_is_written_outside_the_root(self) -> None:
        store = Store(self.tmp / "root")
        bad = [3, {"kind": "x"}, dict(ev("x"), ts="now"), dict(ev("x"), campaign="../escape"), dict(ev("x"), data=[])]
        stored, refused = store.append(bad + [ev("ok")])
        self.assertEqual((stored, len(refused)), (1, 5))
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["root"])
        self.assertEqual(sorted(p.name for p in (self.tmp / "root").iterdir()), ["c1"])


class ServerTests(Tmp):
    def start(self, **kw: object) -> str:
        server = serve(str(self.tmp / "root"), "127.0.0.1", 0, **kw)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def call(self, url: str, body: object = None, token: str | None = None) -> tuple[int, object]:
        req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={TOKEN_HEADER: token} if token else {})
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read()
                return resp.status, json.loads(raw) if resp.headers["Content-Type"] == "application/json" else raw
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_post_then_read_back(self) -> None:
        base = self.start()
        self.assertEqual(self.call(base + "/api/events", ENGINE_RUN), (200, {"ok": True, "stored": 7, "refused": []}))
        self.assertEqual(self.call(base + "/api/events", ENGINE_RUN[0])[1]["stored"], 1)
        code, events = self.call(base + "/api/events?campaign=c1&after=6")
        self.assertEqual((code, [e["seq"] for e in events]), (200, [7, 8]))
        self.assertEqual(self.call(base + "/api/campaigns")[1][0]["events"], 8)
        code, page = self.call(base + "/")
        self.assertEqual(code, 200)
        self.assertIn(b"<title>Campaign monitor</title>", page)

    def test_errors(self) -> None:
        base = self.start(token="s3cret")
        self.assertEqual(self.call(base + "/api/events", ENGINE_RUN)[0], 401)
        self.assertEqual(self.call(base + "/api/events", ENGINE_RUN, token="wrong")[0], 401)
        self.assertEqual(self.call(base + "/api/events", ENGINE_RUN, token="s3cret")[0], 200)
        self.assertEqual(self.call(base + "/api/events?campaign=c1&after=x")[0], 400)
        self.assertEqual(self.call(base + "/api/nope")[0], 404)
        self.assertEqual(self.call(base + "/api/events?campaign=missing"), (200, []))

    def test_dashboard_is_self_contained(self) -> None:
        page = (REAL / "tools/campaign_monitor/static/index.html").read_text()
        for needle in ("http://", "https://", "<script src", "<link "):
            self.assertNotIn(needle, page.replace("http://www.w3.org/2000/svg", ""), needle)
        for kind in ("run.state", "agent.step.start", "workflow.phase.start", "studio.overview", "job.heartbeat"):
            self.assertIn(f'"{kind}"', page, kind)


class RunDirTests(Tmp):
    def run_dir(self) -> Path:
        dst = self.tmp / "run"
        shutil.copytree(FIX / "run", dst)
        return dst

    def test_agents_jsonl_follows_the_engine_run(self) -> None:
        run = self.tmp / "run"
        writer = AgentsWriter(run)
        for e in ENGINE_RUN:
            writer.handle(e)
        lines = [json.loads(line) for line in (run / "agents.jsonl").read_text().splitlines()]
        for line in lines:
            self.assertEqual([x.message for x in AGENT_EVENT.iter_errors(line)], [], line["agent_id"])
        latest = runs.latest_events(lines)
        self.assertEqual(sorted(latest), ["campaign-monitor@defect_migration", "planner@defect_migration"])
        planner = latest["planner@defect_migration"]
        self.assertEqual((planner["type"], planner["state"], planner["placement"]["slurm_jobid"]), ("science", "done", "900002"))
        self.assertEqual(planner["end"], "1970-01-01T00:00:16Z")

    def test_replay_without_write_leaves_the_run_dir_alone(self) -> None:
        run = self.tmp / "run"
        writer = AgentsWriter(run)
        for e in ENGINE_RUN:
            writer.handle(e, write=False)
        self.assertFalse((run / "agents.jsonl").exists())

    def test_agents_are_observed_and_placed_by_what_the_events_say(self) -> None:
        run = self.tmp / "run"
        monitor = {"where": "login", "host": "login1", "slurm_jobid": None}
        writer = AgentsWriter(run, monitor=monitor)
        node = ev("node.registered", 20, node="lux042", gpus=8)
        writer.handle(ev("agent.registered", 19, "scheduler", agent="scheduler", role="service", description="plans"))
        writer.handle(node)
        writer.handle(dict(ev("agent.step.start", 21, "helper", agent="by-hand", step="s", superstep=1), job="local"))
        writer.handle(dict(ev("agent.step.start", 22, "x", agent="pinned", step="s", superstep=1), where="lux_k8s"))
        lines = [json.loads(line) for line in (run / "agents.jsonl").read_text().splitlines()]
        for line in lines:
            self.assertEqual([x.message for x in AGENT_EVENT.iter_errors(line)], [], line["agent_id"])
            self.assertEqual(line["origin"], "observed", line["agent_id"])
        got = {a: (e["placement"]["where"], e["placement"].get("host")) for a, e in runs.latest_events(lines).items()}
        st = "@defect_migration"
        self.assertEqual(got, {"campaign-monitor" + st: ("login", "login1"), "scheduler" + st: ("lux_compute", None),
                               "infra/lux042" + st: ("lux_compute", "lux042"), "by-hand" + st: ("login", None), "pinned" + st: ("lux_k8s", None)})

    def test_monitor_placement_defaults_and_override(self) -> None:
        from campaign_monitor.run_dir import monitor_placement
        self.assertEqual(monitor_placement({"AI4S_MONITOR_HOST": "h"}), {"where": "login", "host": "h", "slurm_jobid": None})
        self.assertEqual(monitor_placement({"SLURM_JOB_ID": "9", "AI4S_MONITOR_HOST": "n1"}), {"where": "lux_compute", "host": "n1", "slurm_jobid": "9"})
        self.assertEqual(monitor_placement({"SLURM_JOB_ID": "9", "AI4S_MONITOR_WHERE": "login", "AI4S_MONITOR_HOST": "n1"})["where"], "login")
        with self.assertRaises(ValueError):
            monitor_placement({"AI4S_MONITOR_WHERE": "ignite"})

    def test_observed_agents_show_up_once_beside_declared_ones(self) -> None:
        run = self.run_dir()
        writer = AgentsWriter(run, monitor={"where": "login", "host": "login1", "slurm_jobid": None})
        cname = overview.build(CAMPAIGN, jobs=[], run_dir=run, now=NOW)["campaign"]
        for e in ENGINE_RUN:
            writer.handle(dict(e, campaign=cname))
        path = run / "agents.jsonl"
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        # the same agent_id as a declared agent: one row, origin stays declared, live state added
        lines.append(dict(lines[0], campaign=cname, agent_id="dft-watch", type="monitor", state="running", ts="2026-12-07T11:00:00Z"))
        path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
        ov = overview.build(CAMPAIGN, jobs=[], run_dir=run, now=NOW)
        rows = {r["agent_id"]: r for r in ov["rows"]}
        self.assertEqual(len(rows), len(ov["rows"]))
        self.assertEqual(rows["dft-watch"]["origin"], "declared")
        self.assertEqual(rows["dft-watch"]["state"], "running")
        self.assertEqual(rows["node-hour-watch"]["origin"], "declared")
        self.assertEqual({rows[a]["origin"] for a in ("planner@defect_migration", "campaign-monitor@defect_migration")}, {"observed"})
        self.assertEqual(rows["planner@defect_migration"]["placement"]["where"], "lux_compute")
        self.assertEqual(rows["campaign-monitor@defect_migration"]["placement"]["where"], "login")
        self.assertEqual(overview.summarize(ov["rows"])["total"]["agents"], len(ov["rows"]))
        # observed agents never enter the node-hour burn
        base = overview.build(CAMPAIGN, jobs=[], run_dir=FIX / "run", now=NOW)
        self.assertEqual(ov["burn"], base["burn"])

    def test_telemetry_files_become_events_once(self) -> None:
        store = Store(self.tmp / "root")
        importer = TelemetryImporter(self.run_dir(), "c1", store)
        importer.poll()
        events = store.after("c1", 0)
        self.assertTrue(events)
        for e in events:
            self.assertEqual([x.message for x in EVENT.iter_errors(e)], [], e["kind"])
        self.assertEqual({e["source"] for e in events}, {"ai4s-telemetry"})
        self.assertIn("job.start", {e["kind"] for e in events})
        self.assertEqual({e["job"] for e in events}, {"900002", "900004"})
        importer.poll()
        TelemetryImporter(self.tmp / "run", "c1", store).poll()
        self.assertEqual(len(store.after("c1", 0)), len(events))

    def test_overview_carries_outcome_counts_per_stage(self) -> None:
        store = Store(self.tmp / "root")
        poller = OverviewPoller(CAMPAIGN, self.run_dir(), "c1", store, use_slurm=False)
        jobs = slurm.merge_jobs(slurm.parse_squeue((FIX / "squeue.txt").read_text(), timezone.utc), slurm.parse_sacct((FIX / "sacct.txt").read_text(), timezone.utc))
        self.assertTrue(poller.poll(jobs, NOW))
        self.assertFalse(poller.poll(jobs, NOW))
        (event,) = store.after("c1", 0)
        self.assertEqual([x.message for x in EVENT.iter_errors(event)], [])
        stages = {s["id"]: s for s in event["data"]["stages"]}
        self.assertEqual(stages["defect_migration"]["outcomes"], {"n": 1, "converged": 1})
        self.assertIsNone(stages["offline_checks"]["outcomes"])
        self.assertNotIn('"energy"', json.dumps(event["data"]))
        (self.tmp / "run/defect_migration/k6").mkdir()
        (self.tmp / "run/defect_migration/k6/outcome.json").write_text(json.dumps({"converged": False}))
        self.assertTrue(poller.poll(jobs, NOW))
        stages = {s["id"]: s for s in store.after("c1", 1)[0]["data"]["stages"]}
        self.assertEqual(stages["defect_migration"]["outcomes"], {"n": 2, "converged": 1})


class FakeVM(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        q = parse_qs(urlparse(self.path).query)
        start, end, step = (float(q[k][0]) for k in ("start", "end", "step"))
        times = [start + i * step for i in range(int((end - start) // step) + 1)]
        series = [{"metric": {"instance": f"{host}.lux:8001", "card": card}, "values": [[t, "50"] for t in times]} for host in ("lux101", "lux102") for card in ("0", "1")]
        body = json.dumps({"status": "success", "data": {"result": series}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


class OmnistatTests(Tmp):
    T0 = 1796637607.0  # the start event of fixture job 900002

    def job_dir(self, vm_port: int, ended: bool = False) -> Path:
        d = self.tmp / "run" / "telemetry" / "900002"
        d.mkdir(parents=True)
        start = {"event": "start", "ts": "2026-12-07T10:00:07Z", "slurm_jobid": "900002", "stage_id": "defect_migration", "source": "omnistat",
                 "hosts": ["lux101", "lux102"], "vm_host": "127.0.0.1", "interval_s": 10, "push_s": 60, "port": vm_port}
        end = {"event": "end", "ts": "2026-12-07T10:05:00Z", "slurm_jobid": "900002"}
        (d / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ([start, end] if ended else [start])))
        return self.tmp / "run"

    def vm(self) -> int:
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeVM)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return httpd.server_address[1]

    def test_samples_of_a_running_job_are_stored_once(self) -> None:
        store = Store(self.tmp / "root")
        sampler = OmnistatSampler(self.job_dir(self.vm()), "c1", store)
        self.assertEqual(sampler.poll(now=self.T0 + 180), 10)
        events = store.after("c1", 0)
        for e in events:
            self.assertEqual([x.message for x in EVENT.iter_errors(e)], [], e["kind"])
        self.assertEqual({(e["kind"], e["source"], e["job"]) for e in events}, {("omnistat.sample", "omnistat", "900002")})
        self.assertEqual(events[0]["data"]["gpus"]["lux101/1"], {"util": 50.0, "power": 50.0, "mem": 50.0, "temp": 50.0})
        self.assertEqual(sampler.poll(now=self.T0 + 180), 0)
        self.assertEqual(OmnistatSampler(self.tmp / "run", "c1", store).poll(now=self.T0 + 210), 3)

    def test_finished_and_unreachable_jobs_store_nothing(self) -> None:
        store = Store(self.tmp / "root")
        self.assertEqual(OmnistatSampler(self.job_dir(self.vm(), ended=True), "c1", store).poll(now=self.T0 + 120), 0)
        shutil.rmtree(self.tmp / "run")
        self.assertEqual(OmnistatSampler(self.job_dir(1), "c1", store).poll(now=self.T0 + 120), 0)

    def test_verify_event_becomes_an_omnistat_status(self) -> None:
        importer = TelemetryImporter(self.tmp / "run", "c1", Store(self.tmp / "root"))
        kind, data = importer.convert({"event": "verify", "ok": True, "gpu_nodes": 2, "label_nodes": 2, "expected": 2, "after_s": 31})
        self.assertEqual((kind, data), ("omnistat.status", {"server": True, "expected": 2, "gpu_nodes": 2, "label_nodes": 2}))


class LauncherPassThrough(unittest.TestCase):
    BLOCK_START = "# Engine event reporting"

    def block(self) -> str:
        text = (REAL / "tools/hpc/campaign_launch.sh").read_text()
        start = text.index(self.BLOCK_START)
        return text[start : text.index("\nfi\n", start) + 4]

    def env_after(self, **env: str) -> dict[str, str]:
        script = f'campaign="{CAMPAIGN}"; stage="{env.pop("STAGE", "")}"\n{self.block()}\nenv | grep "^MATSIM_MONITOR" || true'
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("AI4S_MONITOR", "MATSIM_MONITOR"))}
        out = subprocess.run(["bash", "-euo", "pipefail", "-c", script], env={**clean, **env}, capture_output=True, text=True, check=True).stdout
        return dict(line.split("=", 1) for line in out.splitlines())

    def test_unset_exports_nothing(self) -> None:
        self.assertEqual(self.env_after(STAGE="defect_migration"), {})

    def test_url_campaign_stage_and_token_reach_the_engine(self) -> None:
        got = self.env_after(STAGE="defect_migration", AI4S_MONITOR_URL="http://login1:8900", AI4S_MONITOR_TOKEN="t")
        self.assertEqual(got, {"MATSIM_MONITOR_URL": "http://login1:8900", "MATSIM_MONITOR_CAMPAIGN": "w-alloy-lux",
                               "MATSIM_MONITOR_STAGE": "defect_migration", "MATSIM_MONITOR_TOKEN": "t"})
        self.assertEqual(self.env_after(AI4S_MONITOR_URL="http://login1:8900", AI4S_MONITOR_CAMPAIGN="trial"),
                         {"MATSIM_MONITOR_URL": "http://login1:8900", "MATSIM_MONITOR_CAMPAIGN": "trial"})


if __name__ == "__main__":
    unittest.main()
