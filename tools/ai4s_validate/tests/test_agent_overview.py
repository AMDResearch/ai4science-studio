"""Agent overview (tools/ai4s_agents): Slurm parsing, row building, filters, terminal view, event schema. No cluster, no network."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

from html.parser import HTMLParser

from ai4s_agents import cli, htmlview, overview, slurm, textview
from ai4s_agents import runs
from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
FIX = Path(__file__).parent / "fixtures" / "agents"
CAMPAIGN = REAL / "campaigns/w-alloy-lux/campaign.yaml"
# The fixture Slurm jobs (squeue.txt/sacct.txt) are named walloy-kconv / walloy-qe1024; the w-alloy-lux campaign has no stage for those hand-run
# jobs any more (2026-12-15), so the tests map them onto stages that do exist, the way `--job-map NAME=STAGE` does.
JOB_MAP = {"walloy-kconv": "defect_migration", "walloy-qe1024": "active_learning"}
NOW = datetime(2026, 12, 7, 11, 30, 0, tzinfo=timezone.utc)
EVENT_SCHEMA = json.loads((REAL / "schemas/agents-event.schema.json").read_text())


def fixture_jobs() -> list[dict]:
    q = slurm.parse_squeue((FIX / "squeue.txt").read_text(), timezone.utc)
    f = slurm.parse_sacct((FIX / "sacct.txt").read_text(), timezone.utc)
    return slurm.merge_jobs(q, f)


def snapshot(path: Path) -> dict[str, bytes]:
    return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}


class SlurmParsing(unittest.TestCase):
    def test_durations(self) -> None:
        for text, want in (("1-02:03:04", 93784), ("2:03:04", 7384), ("03:04", 184), ("45", 45), ("UNLIMITED", None), ("", None), ("INVALID", None), ("x-1:00", None)):
            self.assertEqual(slurm.parse_duration(text), want, text)

    def test_state_mapping(self) -> None:
        for raw, want in (("RUNNING", "running"), ("COMPLETING", "running"), ("PENDING", "queued"), ("COMPLETED", "done"), ("TIMEOUT", "failed"),
                          ("OUT_OF_MEMORY", "failed"), ("CANCELLED by 1234", "failed"), ("CANCELLED+", "failed"), ("WEIRD", "unknown"), (None, "unknown")):
            self.assertEqual(slurm.to_state(raw), want, raw)

    def test_squeue_fixture(self) -> None:
        jobs = {j["jobid"]: j for j in slurm.parse_squeue((FIX / "squeue.txt").read_text(), timezone.utc)}
        self.assertEqual(jobs["900002"]["gpus"], 24)  # gres is per node: 8 x 3 nodes
        self.assertEqual(jobs["900002"]["elapsed_s"], 5400)
        self.assertEqual(jobs["900002"]["start"], "2026-12-07T10:00:00Z")
        self.assertIsNone(jobs["900003"]["start"])  # pending: no start
        self.assertEqual((jobs["900003"]["state"], jobs["900003"]["reason"]), ("queued", "Priority"))
        self.assertIsNone(jobs["900009"]["gpus"])  # (null) gres

    def test_sacct_fixture(self) -> None:
        jobs = {j["jobid"]: j for j in slurm.parse_sacct((FIX / "sacct.txt").read_text(), timezone.utc)}
        self.assertEqual((jobs["900001"]["state"], jobs["900001"]["gpus"], jobs["900001"]["nodes"]), ("done", 8, 1))  # TRES gpu is a total
        self.assertEqual((jobs["900004"]["state"], jobs["900004"]["slurm_state"]), ("failed", "TIMEOUT"))
        self.assertEqual(jobs["900005"]["slurm_state"], "CANCELLED")
        self.assertIsNone(jobs["900005"]["start"])

    def test_local_time_is_converted_to_utc(self) -> None:
        from datetime import timedelta
        self.assertEqual(slurm.parse_time("2026-12-07T10:00:00", timezone(timedelta(hours=-5))), "2026-12-07T15:00:00Z")
        self.assertIsNone(slurm.parse_time("Unknown"))
        self.assertIsNone(slurm.parse_time("N/A"))

    def test_squeue_wins_over_sacct(self) -> None:
        jobs = {j["jobid"]: j for j in fixture_jobs()}
        self.assertEqual(jobs["900002"]["source"], "squeue")
        self.assertEqual(len([j for j in fixture_jobs() if j["jobid"] == "900002"]), 1)

    def test_fetch_runs_only_squeue_and_sacct_and_survives_failure(self) -> None:
        calls: list[list[str]] = []

        class CP:
            def __init__(self, rc, out="", err=""):
                self.returncode, self.stdout, self.stderr = rc, out, err

        def runner(cmd, **kw):
            calls.append(cmd)
            return CP(0, (FIX / "squeue.txt").read_text()) if cmd[0] == "squeue" else CP(1, "", "slurm_load_jobs error")

        jobs, problems = slurm.fetch("someone", runner=runner, tz=timezone.utc)
        self.assertEqual({c[0] for c in calls}, {"squeue", "sacct"})
        self.assertEqual(len(jobs), 3)
        self.assertEqual(len(problems), 1)
        self.assertIn("sacct", problems[0])
        with self.assertRaises(ValueError):
            slurm._readonly(["sbatch", "x.sh"])
        _jobs, problems = slurm.fetch("someone", runner=lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("squeue")))
        self.assertEqual(len(problems), 2)

    def test_match_stage(self) -> None:
        ids = ["defect_migration", "active_learning", "kmc"]
        names = {"walloy-kconv": "defect_migration"}
        m = lambda name, tel=None: slurm.match_stage({"name": name}, ids, names, tel)  # noqa: E731
        self.assertEqual(m("walloy-kconv"), "defect_migration")
        self.assertEqual(m("anything", "active_learning"), "active_learning")  # telemetry stage_id wins
        self.assertEqual(m("active-learning"), "active_learning")
        self.assertEqual(m("run-active_learning-v2"), "active_learning")
        self.assertEqual(slurm.match_stage({"name": "walloy-qe1024-retry"}, ids, {"walloy-qe1024": "active_learning"}), "active_learning")  # prefix + dash
        self.assertIsNone(slurm.match_stage({"name": "walloy-qe1024x"}, ids, {"walloy-qe1024": "active_learning"}))
        self.assertIsNone(m("unrelated-job"))
        self.assertIsNone(m("kmc"[:2]))


class RunDir(unittest.TestCase):
    def test_telemetry_and_latest_events(self) -> None:
        tel = runs.read_telemetry(FIX / "run")
        self.assertEqual(set(tel), {"900002", "900004"})
        t = tel["900002"]
        self.assertEqual((t["stage_id"], t["source"], t["hosts"], t["last_heartbeat"], t["gpu_util_mean"], t["bad_lines"]),
                         ("defect_migration", "omnistat", ["lux101", "lux102", "lux103"], "2026-12-07T11:29:55Z", 43.25, 1))
        self.assertEqual((tel["900004"]["source"], tel["900004"]["reason"], tel["900004"]["end"]), ("none", "module missing", "2026-12-06T14:00:02Z"))
        ev, _ = runs.read_jsonl(FIX / "run/agents.jsonl")
        self.assertEqual(runs.latest_events(ev)["kconv-watch@defect_migration"]["state"], "waiting-approval")

    def test_artifacts_keyed_by_stage(self) -> None:
        a = runs.find_artifacts(FIX / "run", ["defect_migration", "active_learning"])
        self.assertEqual(a["defect_migration"]["n_converged"], 1)
        self.assertEqual(a["defect_migration"]["energy"], -1234.5)
        self.assertEqual(sorted(a["defect_migration"]["artifacts"]), ["defect_migration/k4/outcome.json", "defect_migration/k4/workload.json"])

    def test_missing_run_dir_is_empty_not_an_error(self) -> None:
        self.assertEqual(runs.read_telemetry(FIX / "nope"), {})
        self.assertEqual(runs.read_jsonl(FIX / "nope/agents.jsonl"), ([], 0))


class Overview(unittest.TestCase):
    def build(self, **kw):
        kw.setdefault("now", NOW)
        kw.setdefault("job_map", JOB_MAP)
        return overview.build(CAMPAIGN, **kw)

    def test_dry_run_has_not_started_stage_agents_and_no_running(self) -> None:
        ov = self.build()
        rows = {r["agent_id"]: r for r in ov["rows"]}
        self.assertEqual({k for k, r in rows.items() if r["origin"] == "stage-job"},
                         {"stage:defect_migration", "stage:active_learning", "stage:defect_migration", "stage:active_learning", "stage:hpo"})  # dft_validation is a login stage since Max prepares inputs only
        self.assertEqual({k for k, r in rows.items() if r["origin"] == "declared"}, {"dft-watch", "node-hour-watch"})  # campaigns/w-alloy-lux top-level agents:
        self.assertEqual({r["state"] for r in rows.values() if r["origin"] == "declared"}, {"not-started"})
        self.assertEqual(rows["stage:defect_migration"]["state"], "not-started")
        self.assertEqual(rows["stage:active_learning"]["state"], "not-started")
        self.assertIn("approval", (rows["stage:defect_migration"]["waiting_on"] or ""))
        self.assertEqual(rows["stage:defect_migration"]["authority"], "needs-approval")
        self.assertNotIn("running", {r["state"] for r in ov["rows"]})
        self.assertTrue(all(r["placement"]["where"] == "lux_compute" for r in ov["rows"] if r["origin"] == "stage-job"))
        self.assertTrue(all(r["placement"]["where"] == "login" for r in ov["rows"] if r["origin"] == "declared"))
        st = {s["id"]: s for s in ov["stages"]}
        self.assertEqual(st["offline_checks"]["state"], "unknown")  # login stage: not visible to Slurm
        self.assertEqual(st["offline_checks"]["where"], "login")
        self.assertEqual(st["defect_migration"]["where"], "lux_compute")
        self.assertIn(("finetune_ensemble", "active_learning"), [tuple(e) for e in ov["edges"]])

    def test_ignite_is_a_dependency_never_a_placement(self) -> None:
        ov = self.build(jobs=fixture_jobs(), run_dir=FIX / "run")
        # Max's campaign default binding is claude-opus-amazon (Bedrock through MAG), not an Ignite-hosted one: the dependency follows
        # llm.default; the Ignite-hosted reading is checked on a synthetic site binding.
        self.assertEqual((ov["dependencies"][0]["kind"], ov["dependencies"][0]["binding"]), ("llm", "claude-opus-amazon"))
        dep = overview._llm_dependency({"llm": {"bindings": {"b": {"description": "Ignite-hosted vLLM.", "model": "m"}}}}, {"llm": {"default": "b"}})
        self.assertEqual(dep["hosted_by"], "Ignite")
        for r in ov["rows"]:
            self.assertIn(r["placement"]["where"], ("login", "lux_compute", "lux_k8s"))
            self.assertNotIn("ignite", json.dumps(r["placement"]).lower())

    def test_live_fixture_rows(self) -> None:
        ov = self.build(jobs=fixture_jobs(), run_dir=FIX / "run", node_cap=100.0)
        rows = {r["agent_id"]: r for r in ov["rows"]}
        run = rows["stage:defect_migration/900002"]
        self.assertEqual((run["state"], run["slurm_state"], run["run_id"], run["parent_id"]), ("running", "RUNNING", "900002", "stage:defect_migration"))
        self.assertEqual((run["placement"]["nodes"], run["placement"]["gpus"], run["placement"]["hosts"]), (3, 24, ["lux101", "lux102", "lux103"]))
        self.assertEqual(run["systems"]["node_hours_consumed"], 4.5)
        self.assertEqual(run["systems"]["node_hours_reserved"], 6.0)
        self.assertEqual(run["last_heartbeat"], "2026-12-07T11:29:55Z")
        self.assertEqual(run["telemetry"]["source"], "omnistat")
        self.assertEqual(overview.row_age_s(run, NOW), 5400)
        self.assertEqual(overview.heartbeat_age_s(run, NOW), 5)
        self.assertEqual(run["science"]["n_converged"], 1)
        self.assertEqual(rows["stage:defect_migration/900001"]["state"], "done")
        self.assertEqual(rows["stage:defect_migration/900004"]["state"], "failed")
        self.assertEqual(rows["stage:defect_migration/900004"]["telemetry"]["source"], "none")
        q = rows["stage:active_learning/900003"]
        self.assertEqual((q["state"], q["waiting_on"], q["systems"]["node_hours_consumed"], q["systems"]["node_hours_reserved"]), ("queued", "Priority", 0.0, 96.0))
        c = rows["stage:active_learning/900005"]  # cancelled while pending: never ran, booked nothing
        self.assertEqual((c["state"], c["systems"]["node_hours_reserved"], c["systems"]["node_hours_consumed"]), ("failed", 0.0, 0.0))
        self.assertNotIn("stage:active_learning", rows)  # replaced by its jobs
        self.assertEqual(ov["unmatched_jobs"], 1)  # unrelated-job
        st = {s["id"]: s["state"] for s in ov["stages"]}
        self.assertEqual((st["defect_migration"], st["active_learning"]), ("running", "queued"))
        b = ov["burn"]
        self.assertEqual((b["cap_node_hours"], b["consumed_done"], b["consumed_running"]), (100.0, 5.083, 4.5))
        self.assertEqual(b["committed_remaining"], 97.5)  # 1.5 left on the running job + 96 for the queued one

    def test_sacct_gpus_inferred_from_exclusive_nodes(self) -> None:
        job = {"jobid": "900100", "name": "walloy-qe1024-retry", "slurm_state": "COMPLETED", "state": "done", "partition": "batch", "nodes": 8, "gpus": None,
               "elapsed_s": 3600.0, "limit_s": 7200.0, "start": "2026-12-06T10:00:00Z", "end": "2026-12-06T11:00:00Z", "submit": None, "nodelist": "lux[041-048]",
               "reason": None, "exitcode": "0:0", "source": "sacct"}
        row = next(r for r in self.build(jobs=[job])["rows"] if r["agent_id"] == "stage:active_learning/900100")
        self.assertEqual((row["placement"]["gpus"], row["systems"]["node_hours_consumed"]), (64, 8.0))

    def test_events_override_and_add_rows(self) -> None:
        ov = self.build(jobs=fixture_jobs(), run_dir=FIX / "run")
        rows = {r["agent_id"]: r for r in ov["rows"]}
        w = rows["kconv-watch@defect_migration"]
        self.assertEqual((w["state"], w["waiting_on"], w["type"]), ("waiting-approval", "approve resubmit", "monitor"))
        self.assertEqual(rows["notes-bot"]["state"], "done")
        self.assertTrue(any("unreadable" in p for p in ov["problems"]))

    def test_rows_conform_to_event_schema(self) -> None:
        v = Draft202012Validator(EVENT_SCHEMA)
        for ov in (self.build(), self.build(jobs=fixture_jobs(), run_dir=FIX / "run")):
            for r in ov["rows"]:
                errs = [e.message for e in v.iter_errors(r)]
                self.assertEqual(errs, [], r["agent_id"])
        self.assertTrue(list(v.iter_errors({"schema": "ai4s-agent-event/1", "agent_id": "a", "campaign": "c", "type": "llm", "state": "running", "ts": "2026-12-07T00:00:00Z"})))

    def test_run_dir_is_never_modified(self) -> None:
        before = snapshot(FIX / "run")
        self.build(jobs=fixture_jobs(), run_dir=FIX / "run")
        self.assertEqual(snapshot(FIX / "run"), before)

    def test_telemetry_only_job_without_slurm_access(self) -> None:
        ov = self.build(run_dir=FIX / "run")  # no squeue/sacct data at all
        rows = {r["agent_id"]: r for r in ov["rows"]}
        self.assertEqual(rows["stage:defect_migration/900004"]["state"], "done")  # events.jsonl has an end event
        self.assertEqual(rows["stage:defect_migration/900002"]["state"], "unknown")  # started, no end, no Slurm answer: not claimed running
        self.assertEqual(rows["stage:defect_migration/900002"]["placement"]["nodes"], 3)


class Declared(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for d in ("schemas", "sites", "campaigns"):
            shutil.copytree(REAL / d, self.tmp / d)
        (self.tmp / "material_science").symlink_to(REAL / "material_science")
        self.path = self.tmp / "campaigns/w-alloy-lux/campaign.yaml"

    def with_agents(self) -> overview:
        data = yaml.safe_load(self.path.read_text())
        st = next(s for s in data["stages"] if s["id"] == "defect_migration")
        st["agents"] = [{"name": "kconv-watch", "kind": "monitor", "intent": "watch pw.out convergence and GPU utilization", "authority": "read-only"}]
        data["agents"] = [{"name": "env-guard", "kind": "infra", "intent": "check modules and Lustre before submit", "authority": "read-only"},
                          {"name": "tuner", "kind": "optimize", "scope": "group", "targets": ["defect_migration", "active_learning"], "placement": "lux_k8s"}]
        self.path.write_text(yaml.safe_dump(data, sort_keys=False))
        return overview.build(self.path, root=self.tmp, now=NOW)

    def test_declared_rows(self) -> None:
        ov = self.with_agents()
        rows = {r["agent_id"]: r for r in ov["rows"]}
        w = rows["kconv-watch@defect_migration"]
        self.assertEqual((w["type"], w["origin"], w["state"], w["authority"], w["placement"]["where"]), ("monitor", "declared", "not-started", "read-only", "login"))
        self.assertEqual(w["intent"], "watch pw.out convergence and GPU utilization")
        self.assertEqual(rows["env-guard"]["stages"][:2], ["stage_pseudopotentials", "offline_checks"])
        self.assertIsNone(rows["env-guard"]["stage_id"])
        t = rows["tuner"]
        self.assertEqual((t["type"], t["placement"]["where"], t["stages"]), ("optimizer", "lux_k8s", ["defect_migration", "active_learning"]))  # optimize -> optimizer
        v = Draft202012Validator(EVENT_SCHEMA)
        self.assertEqual([e.message for r in ov["rows"] for e in v.iter_errors(r)], [])

    def test_blocked_stage_row(self) -> None:
        # w-alloy-lux has no stage-job with `blocked:` since dft_1024_scf was removed (2026-12-15): set the field on a copy
        data = yaml.safe_load(self.path.read_text())
        next(s for s in data["stages"] if s["id"] == "defect_migration")["blocked"] = "hand-run only: needs a signed approval. Second sentence."
        self.path.write_text(yaml.safe_dump(data, sort_keys=False))
        row = next(r for r in overview.build(self.path, root=self.tmp, now=NOW)["rows"] if r["agent_id"] == "stage:defect_migration")
        self.assertEqual((row["state"], row["waiting_on"]), ("blocked", "hand-run only: needs a signed approval."))


class Views(unittest.TestCase):
    def setUp(self) -> None:
        self.ov = overview.build(CAMPAIGN, jobs=fixture_jobs(), run_dir=FIX / "run", now=NOW, node_cap=100.0, job_map=JOB_MAP)

    def test_filters(self) -> None:
        rows = self.ov["rows"]
        self.assertEqual({r["type"] for r in overview.apply_filters(rows, types={"monitor"})}, {"monitor"})
        self.assertEqual({r["state"] for r in overview.apply_filters(rows, states={"running", "queued"})}, {"running", "queued"})
        self.assertEqual({r["placement"]["where"] for r in overview.apply_filters(rows, wheres={"login"})}, {"login"})
        both = overview.apply_filters(rows, types={"science"}, states={"failed"})
        self.assertEqual({r["agent_id"] for r in both}, {"stage:defect_migration/900004", "stage:active_learning/900005"})
        self.assertEqual(overview.apply_filters(rows, types={"infra"}), [])
        on_1024 = overview.apply_filters(rows, stages={"active_learning"})
        self.assertEqual({r["stage_id"] for r in on_1024 if r["origin"] == "stage-job"}, {"active_learning"})
        self.assertIn("dft-watch", {r["agent_id"] for r in on_1024})  # group-scoped declared agents match on every stage they cover
        self.assertNotIn("stage:dft_validation", {r["agent_id"] for r in on_1024})
        s = overview.summarize(rows)
        self.assertEqual(s["state"]["running"], 1)
        self.assertEqual(s["type"]["science"], 6)

    def test_text_table_and_summary(self) -> None:
        text = textview.render(self.ov, NOW)
        head = text.splitlines()[2].split()
        self.assertEqual(head, ["ID", "TYPE", "INTENT", "WHERE", "STATE", "AGE", "NODES/GPUS", "NODE-H", "HEARTBEAT"])
        self.assertIn("by type : monitor 3, science 6, helper 1", text)
        self.assertIn("running 1", text)
        self.assertIn("5s ago", text)
        self.assertIn("1h30m", text)
        self.assertIn("of cap 100", text)
        self.assertIn("dependency, not a placement", text)
        self.assertNotIn("account", text.lower())
        only = textview.render(self.ov, NOW, states={"running"})
        self.assertIn("1 of 10 agents shown", only)
        self.assertNotIn("stage:active_learning", only)

    def test_fmt_dur(self) -> None:
        self.assertEqual([textview.fmt_dur(x) for x in (None, 5, 120, 5400, 90000, 400000)], ["-", "5s", "2m", "1h30m", "25h00m", "4d15h"])


class Cli(unittest.TestCase):
    def run_cli(self, *args: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main([str(CAMPAIGN), *args])
        return rc, buf.getvalue()

    def base(self) -> list[str]:
        return ["--squeue-file", str(FIX / "squeue.txt"), "--sacct-file", str(FIX / "sacct.txt"), "--run-dir", str(FIX / "run"),
                "--now", "2026-12-07T11:30:00Z", "--job-map", "walloy-kconv=defect_migration", "--job-map", "walloy-qe1024=active_learning"]

    def test_json_filtered(self) -> None:
        old = os.environ.get("TZ")
        os.environ["TZ"] = "UTC"
        import time
        time.tzset()
        try:
            rc, out = self.run_cli(*self.base(), "--json", "--state", "running", "--type", "science,monitor")
        finally:
            if old is None:
                del os.environ["TZ"]
            else:
                os.environ["TZ"] = old
            time.tzset()
        self.assertEqual(rc, 0)
        d = json.loads(out)
        self.assertEqual([r["agent_id"] for r in d["rows"]], ["stage:defect_migration/900002"])
        self.assertEqual(d["summary"]["state"], {"running": 1})
        self.assertEqual(d["schema"], "ai4s-agent-overview/1")

    def test_jsonl_lines_are_events(self) -> None:
        rc, out = self.run_cli(*self.base(), "--jsonl", "--type", "monitor,helper")
        self.assertEqual(rc, 0)
        v = Draft202012Validator(EVENT_SCHEMA)
        lines = [json.loads(x) for x in out.splitlines()]
        self.assertEqual({x["agent_id"] for x in lines}, {"kconv-watch@defect_migration", "notes-bot", "dft-watch", "node-hour-watch"})
        for x in lines:
            self.assertEqual(list(v.iter_errors(x)), [])

    def test_no_slurm_dry_run_prints_table(self) -> None:
        rc, out = self.run_cli("--no-slurm", "--now", "2026-12-07T11:30:00Z")
        self.assertEqual(rc, 0)
        self.assertIn("not-started", out)
        self.assertIn("stage:defect_migration", out)

    def test_invalid_filter_value_exits_2(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            cli.main([str(CAMPAIGN), "--type", "llm", "--no-slurm"])
        self.assertEqual(cm.exception.code, 2)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main([str(CAMPAIGN), "--where", "ignite", "--no-slurm"])  # Ignite is not a placement


class VoidAwareParser(HTMLParser):
    VOID = {"meta", "br", "hr", "img", "input", "link", "path", "rect", "circle", "line", "use", "col"}  # svg shapes are self-closed in our output

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.urls: list[str] = []

    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if v and ("http://" in v or "https://" in v) and k != "xmlns":
                self.urls.append(v)
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        for k, v in attrs:
            if v and ("http://" in v or "https://" in v):
                self.urls.append(v)

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}> (open: {self.stack[-3:]})")
        else:
            self.stack.pop()


class Html(unittest.TestCase):
    def setUp(self) -> None:
        self.live = overview.build(CAMPAIGN, now=NOW)
        self.sample = overview.build(CAMPAIGN, jobs=fixture_jobs(), run_dir=FIX / "run", now=NOW, node_cap=100.0, job_map=JOB_MAP)
        self.page = htmlview.render(self.live, NOW, self.sample)

    def test_well_formed_and_self_contained(self) -> None:
        p = VoidAwareParser()
        p.feed(self.page)
        self.assertEqual(p.errors, [])
        self.assertEqual(p.stack, [])
        self.assertEqual(p.urls, [])  # no network references
        for needle in ("<script src", "<link ", "@import", "url(http", "fetch(", "XMLHttpRequest"):
            self.assertNotIn(needle, self.page)

    def test_sample_section_is_labelled_and_live_section_is_not(self) -> None:
        live, _, sample = self.page.partition('id="sample"')
        self.assertIn("SAMPLE: built from test fixtures", sample)
        self.assertNotIn("SAMPLE:", live.split('id="live"')[1])
        self.assertIn("dry run: nothing running", live)

    def test_every_state_type_and_filter_present_with_icon_and_label(self) -> None:
        for s in ("running", "queued", "waiting for approval", "blocked", "done", "failed", "not started", "unknown / not tracked"):
            self.assertIn(s, self.page)
        for t in ("monitor", "infra", "optimizer", "science", "helper"):
            self.assertIn(f'data-value="{t}"' if t in ("science", "monitor", "helper") else t, self.page)
        for st, (_label, sym, _var) in htmlview.STATE_STYLE.items():
            self.assertIn(f'<symbol id="{sym}"', self.page)
        self.assertIn('data-group="type" data-value="science"', self.page)
        self.assertIn('data-group="where" data-value="login"', self.page)
        self.assertIn('data-group="state" data-value="running"', self.page)
        self.assertIn("Stage table (same data as the graph)", self.page)  # table view of the graph
        self.assertIn("Burn table view", self.page)
        self.assertIn("dependency, not a placement", self.page)
        self.assertNotIn("account", self.page.lower().replace("accountability", ""))

    def test_text_is_escaped(self) -> None:
        ov = copy.deepcopy(self.sample)
        ov["rows"][0]["intent"] = "<script>alert(1)</script>"
        page = htmlview.render(ov, NOW)
        self.assertNotIn("<script>alert(1)</script>", page)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", page)

    def test_type_palette_is_the_fixed_validated_order(self) -> None:
        from ai4s_agents import TYPES
        self.assertEqual(tuple(htmlview.TYPE_COLORS), TYPES)
        self.assertEqual([c[0] for c in htmlview.TYPE_COLORS.values()], ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"])
        self.assertEqual([c[1] for c in htmlview.TYPE_COLORS.values()], ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181"])
        from ai4s_agents import STATES
        self.assertEqual(set(htmlview.STATE_STYLE), set(STATES))

    def test_dag_layout_has_no_overlaps_and_fits_labels(self) -> None:
        lay = htmlview.dag_layout(self.live["stages"], self.live["edges"])
        pos = lay["pos"]
        self.assertEqual(set(pos), {s["id"] for s in self.live["stages"]})
        boxes = list(pos.values())
        for i, (x1, y1) in enumerate(boxes):
            self.assertLess(x1 + htmlview.NODE_W, lay["width"] + 1)
            for x2, y2 in boxes[i + 1:]:
                apart = abs(x1 - x2) >= htmlview.NODE_W or abs(y1 - y2) >= htmlview.NODE_H
                self.assertTrue(apart, ((x1, y1), (x2, y2)))
        for a, b in self.live["edges"]:
            self.assertLess(lay["layer"][a], lay["layer"][b])  # edges always point right
        for w, (y, h) in lay["lanes"].items():  # every node sits inside its own lane box
            for s in self.live["stages"]:
                if s["where"] == w:
                    self.assertTrue(y <= pos[s["id"]][1] and pos[s["id"]][1] + htmlview.NODE_H <= y + h, s["id"])
        # label fits: 11 px monospace ~6.6 px per char from x+28 inside the node box
        self.assertLessEqual(25 * 6.6 + 28, htmlview.NODE_W)

    def test_burn_bar_over_cap_and_no_cap(self) -> None:
        self.assertIn("over cap", htmlview.burn_bar(self.sample))
        self.assertIn("no cap set", htmlview.burn_bar(self.live))
        b = copy.deepcopy(self.sample)
        b["burn"]["cap_node_hours"] = 500.0
        self.assertNotIn("over cap", htmlview.burn_bar(b))

    def test_cli_writes_html(self) -> None:
        out = Path(tempfile.mkdtemp()) / "o.html"
        self.addCleanup(shutil.rmtree, out.parent, True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main([str(CAMPAIGN), "--no-slurm", "--html", str(out), "--now", "2026-12-07T11:30:00Z"])
        self.assertEqual(rc, 0)
        self.assertTrue(out.read_text().startswith("<!doctype html>"))
        self.assertNotIn('id="sample"', out.read_text())

    def test_cli_sample_section_uses_its_own_clock(self) -> None:
        out = Path(tempfile.mkdtemp()) / "o.html"
        self.addCleanup(shutil.rmtree, out.parent, True)
        with contextlib.redirect_stdout(io.StringIO()):
            rc = cli.main([str(CAMPAIGN), "--no-slurm", "--html", str(out), "--now", "2027-06-01T00:00:00Z", "--sample-from", str(FIX)])
        self.assertEqual(rc, 0)
        page = out.read_text()
        live, _, sample = page.partition('id="sample"')
        self.assertIn("SAMPLE: built from test fixtures", sample)
        self.assertIn("5s ago", sample)  # heartbeat age relative to the fixture clock (11:30:00), not to --now
        self.assertNotIn("5s ago", live)


if __name__ == "__main__":
    unittest.main()
