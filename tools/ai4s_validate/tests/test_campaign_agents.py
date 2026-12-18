"""Campaign agents: coordinator, approvals, search spaces, HPO, SCF tuning and UQ calibration (no LLM, no Slurm)."""
import datetime as dt
import json
import os
import stat
from unittest.mock import patch
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
CAMP = ROOT / "campaigns" / "w-alloy-lux"

from campaign_agents import approvals, coordinator, graph, hpo, launch, policy, scf_tuning, search, stage_agents, state, uq_calibration  # noqa: E402


class GraphTest(unittest.TestCase):
    def test_al_pilot_exit_uses_snapshot_not_worker_variables(self):
        import shlex
        import subprocess

        original = (CAMP / "stages/active_learning_fanout.sh").read_text()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / "stages"
            stage.mkdir()
            (stage / "_common.sh").write_text(
                'PROJECT_ROOT="$MATSIM_AGENTS_REPO"\n'
                'STAGE_DIR="$AL_STAGE_DIR"\nALLOY_CONFIG=unused\n'
                'require_engine_pin() { :; }\n'
            )
            engine = root / "engine"
            runtime = engine / ".venv/bin/python"
            runtime.parent.mkdir(parents=True)
            runtime.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -S "$@"\n')
            runtime.chmod(0o755)
            helper = engine / "deployments/common/hydragnn-env.sh"
            helper.parent.mkdir(parents=True)
            helper.write_text("hydragnn_export_pythonpath() { :; }\n")
            modules = root / "modules"
            modules.mkdir()
            for module in ("torch", "torch_scatter", "hydragnn"):
                (modules / f"{module}.py").write_text("")
            fanout = root / "fanout"
            fanout.mkdir()
            (fanout / "fanout-plan.json").write_text(json.dumps({"shards": [{}], "agents_per_temperature": 1}))
            snapshot = fanout / "pilot.sh"
            snapshot.write_text(original)
            (stage / "active_learning_fanout.sh").write_text("exit 99\n")
            for role in ("full", "explore", "dft"):
                result = subprocess.run(
                    ["bash", str(snapshot)],
                    env={"PATH": os.environ["PATH"], "MATSIM_AGENTS_REPO": str(engine),
                         "AL_STAGE_DIR": str(stage), "AL_FANOUT_DIR": str(fanout),
                         "OUTPUT_DIR": str(root / "output"), "AL_FANOUT_MODE": "pilot",
                         "AL_TIER": "54", "AL_PILOT_ROLE": role,
                         "SLURM_JOB_END_TIME": "1", "PYTHONPATH": str(modules)},
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("insufficient allocation time", result.stderr)
                self.assertNotIn("unbound variable", result.stderr)
            self.assertIn('"${pilot_script}")', original)

    def test_dft_pilots_wait_for_their_explorers(self):
        import subprocess

        script = (CAMP / "stages/active_learning_fanout.sh").read_text()
        loop = "while read -r tier pilots nodes minutes role; do" + script.split(
            "while read -r tier pilots nodes minutes role; do", 1)[1].split('done <<< "${pools}"', 1)[0] + 'done <<< "${pools}"'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = root / "sbatch.calls"
            harness = (
                "set -euo pipefail\n"
                f"FANOUT={root}; OUTPUT_DIR={root}; STAGE_DIR={root}; ACCOUNT=a; BUDGET_RESERVED=1; deferred=0; gpu_wrap=(); pilot_script=p\n"
                "touch \"$FANOUT/submitted-jobs.txt\"\n"
                "submitted_pilots() { echo 0; }\nsubmit_headroom() { echo -1; }\n"
                f"submit_with_backoff() {{ n=$((101 + $(cat {calls} 2>/dev/null | wc -l))); echo \"$n $*\" >> {calls}; echo $n; }}\n"
                "pools=$'54 3 1 120 explore\\n54 3 4 120 dft\\n128 3 1 75 full'\n"
            )
            subprocess.run(["bash", "-c", harness + loop], check=True, capture_output=True, text=True)
            lines = calls.read_text().splitlines()
        explore, dft, full = lines
        self.assertIn("AL_PILOT_ROLE=explore", explore)
        self.assertIn("AL_PILOT_ROLE=dft", dft)
        self.assertIn(f"--dependency=after:{explore.split()[0]}", dft)
        self.assertNotIn("--dependency", explore + full)

    def test_al_script_rejects_import_failures_before_scheduler_or_claims(self):
        import shlex
        import subprocess

        for mode in ("submit", "pilot"):
            for failure in ("missing_module", "library_load"):
                with self.subTest(mode=mode, failure=failure), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    stage = root / "stages"
                    stage.mkdir()
                    script = stage / "active_learning_fanout.sh"
                    script.write_text((CAMP / "stages/active_learning_fanout.sh").read_text())
                    (stage / "_common.sh").write_text(
                        'PROJECT_ROOT="$MATSIM_AGENTS_REPO"\n'
                        'STAGE_DIR="$(dirname "${BASH_SOURCE[0]}")"\n'
                        'ALLOY_CONFIG="$STAGE_DIR/alloy.yaml"\n'
                        'require_engine_pin() { :; }\n'
                    )
                    engine = root / "engine"
                    helper = engine / "deployments/common/hydragnn-env.sh"
                    helper.parent.mkdir(parents=True)
                    helper.write_text("hydragnn_export_pythonpath() { :; }\n")
                    modules = root / "modules"
                    modules.mkdir()
                    (modules / "torch.py").write_text("")
                    (modules / "hydragnn.py").write_text("")
                    (modules / "torch_scatter.py").write_text(
                        "import missing_al_runtime_dependency\n" if failure == "missing_module"
                        else "import ctypes\nctypes.CDLL('/nonexistent/al-runtime-library.so')\n"
                    )
                    runtime = engine / ".venv/bin/python"
                    runtime.parent.mkdir(parents=True)
                    runtime.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -S "$@"\n')
                    runtime.chmod(0o755)
                    scheduler = root / "bin/sbatch"
                    scheduler.parent.mkdir()
                    marker = root / "submitted"
                    scheduler.write_text(f"#!/bin/sh\ntouch {shlex.quote(str(marker))}\nexit 99\n")
                    scheduler.chmod(0o755)
                    output = root / "output"
                    result = subprocess.run(
                        ["bash", str(script)],
                        env={"PATH": f"{scheduler.parent}{os.pathsep}{os.environ['PATH']}",
                             "AL_FANOUT_MODE": mode, "AL_TIER": "54", "AL_RUN": "0",
                             "MATSIM_AGENTS_REPO": str(engine), "MATSIM_PY": "/wrong/test-python",
                             "OUTPUT_DIR": str(output), "AL_FANOUT_DIR": str(output / "active-learning-fanout"),
                             "PYTHONPATH": str(modules)},
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(result.returncode, 7, result.stderr)
                    self.assertIn("AL dependency preflight failed", result.stderr)
                    self.assertIn("ModuleNotFoundError" if failure == "missing_module" else "OSError", result.stderr)
                    self.assertFalse(marker.exists(), "broken runtime reached sbatch")
                    self.assertFalse((output / "active-learning-fanout/claims").exists())

    def test_al_runtime_preflight_blocks_broken_dependencies(self):
        import subprocess

        script = (CAMP / "stages/active_learning_fanout.sh").read_text()
        function = "al_runtime_preflight() (" + script.split("al_runtime_preflight() (", 1)[1].split("\n)", 1)[0] + "\n)"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            helper = root / "deployments/common/hydragnn-env.sh"
            helper.parent.mkdir(parents=True)
            helper.write_text("hydragnn_export_pythonpath() { :; }\n")
            python = root / "python"
            for status in (0, 1):
                python.write_text(f"#!/bin/sh\nexit {status}\n")
                python.chmod(0o755)
                result = subprocess.run(
                    ["bash", "-eu", "-c", function + "\nal_runtime_preflight"],
                    env={**os.environ, "PROJECT_ROOT": str(root), "MATSIM_PY": str(python)},
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, status)
        submit = script.split("  submit)\n", 1)[1]
        self.assertLess(submit.index("al_runtime_preflight ||"), submit.index("sbatch"))
        pilot = script.split("  pilot)\n", 1)[1]
        self.assertLess(pilot.index("al_runtime_preflight ||"), pilot.index('mkdir "${claim}"'))
        self.assertLess(pilot.index("al_device_preflight ||"), pilot.index('mkdir "${claim}"'))
        self.assertIn("import sys, torch, torch_scatter, hydragnn", function)

    def test_al_pilot_gpu_preflight_exercises_scatter_before_claims(self):
        script = (CAMP / "stages/active_learning_fanout.sh").read_text()
        function = "al_device_preflight() (" + script.split("al_device_preflight() (", 1)[1].split("\n)", 1)[0] + "\n)"
        self.assertIn("qualify_torch_pyg_device.py", function)
        self.assertIn("--device cuda", function)
        self.assertIn("--output", function)
        pilot = script.split("  pilot)\n", 1)[1]
        self.assertLess(pilot.index("al_device_preflight ||"), pilot.index('mkdir "${claim}"'))

    def test_al_workers_replace_inherited_test_python(self):
        import subprocess

        script = (CAMP / "stages/active_learning_fanout.sh").read_text()
        selection = script.split("set -euo pipefail\n", 1)[1].split('\nsource "', 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            engine = root / "engine-pin"
            engine.mkdir()
            runtime = root / "matsim-agents/.venv/bin/python"
            runtime.parent.mkdir(parents=True)
            runtime.write_text("#!/bin/sh\nexit 0\n")
            runtime.chmod(0o755)
            for mode, arguments, execute in (("pilot", [], "0"), ("worker", [], "0"),
                                              ("submit", [], "0"), ("", ["--worker"], "0"),
                                              ("", [], "1")):
                result = subprocess.run(
                    ["bash", "-eu", "-c", selection + '\nprintf "%s" "$MATSIM_PY"', "test", *arguments],
                    env={**os.environ, "AL_FANOUT_MODE": mode,
                         "AL_RUN": execute,
                         "MATSIM_AGENTS_REPO": str(engine), "MATSIM_PY": "/wrong/test-python"},
                    capture_output=True, text=True, check=True,
                )
                self.assertEqual(result.stdout, str(runtime))
            pinned_runtime = engine / ".venv/bin/python"
            pinned_runtime.parent.mkdir(parents=True)
            pinned_runtime.write_text("#!/bin/sh\nexit 0\n")
            pinned_runtime.chmod(0o755)
            environment = {**os.environ, "AL_FANOUT_MODE": "worker",
                           "MATSIM_AGENTS_REPO": str(engine), "MATSIM_PY": "/wrong/test-python"}
            command = ["bash", "-eu", "-c", selection + '\nprintf "%s" "$MATSIM_PY"']
            result = subprocess.run(command, env=environment, capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout, str(pinned_runtime))
            pinned_runtime.unlink()
            runtime.unlink()
            result = subprocess.run(command, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 7)
            self.assertIn("production Python unavailable", result.stderr)
        driver = (CAMP / "deployments-lux/run-hypotheses-driver.sh").read_text()
        self.assertIn('MATSIM_PY="${py}"', driver)
        self.assertNotIn('MATSIM_PY="${MATSIM_PY:-${py}}"', driver)
        watchdog = (CAMP / "deployments-lux/driver-watchdog.sh").read_text()
        self.assertIn('py="${engine}/.venv/bin/python"', watchdog)
        self.assertNotIn('py="${MATSIM_PY:-', watchdog)
        self.assertIn('env -u MATSIM_AGENTS_REPO -u MATSIM_PY', watchdog)

    def test_short_training_jobs_and_longer_54_atom_pilots(self):
        campaign = yaml.safe_load((CAMP / "campaign.yaml").read_text())
        stages = {stage["id"]: stage for stage in campaign["stages"]}
        pools = campaign["active_learning"]["pilots"]["per_tier"]
        self.assertEqual(pools["54"]["minutes"], 120)
        self.assertEqual(pools["128"]["minutes"], 75)
        self.assertEqual(sum(pool["pilots"] * pool["nodes"] * pool["minutes"] / 60
                             + pool.get("explore", {}).get("pilots", 0) * pool.get("explore", {}).get("minutes", 0) / 60
                             for pool in pools.values()), stages["active_learning"]["node_hours"])
        self.assertEqual(stages["finetune"]["node_hours"], 0.5)
        self.assertEqual(stages["finetune_ensemble"]["node_hours"], 0.5)
        self.assertEqual(stages["transmutation_timeline"]["walltime"], "00:15:00")
        for stage, default in [("finetune", "00:30:00"), ("finetune_ensemble", "00:15:00")]:
            self.assertIn('${FT_WALLTIME:-' + default + '}',
                          (CAMP / "stages" / (stage + ".sh")).read_text())

    def test_w_alloy_graph_loads_and_mlip_stages_wait_for_the_gate(self):
        c = graph.load(CAMP / "campaign.yaml")
        roles = c.data["llm"]["roles"]
        expected = {"setup", "radiation", "dft", "model", "physics", "kinetics", "classification",
                    "reviewer", "reporter", "clerk", "hpo", "scf_tuning", "active_learning"}
        self.assertTrue(expected <= set(roles))
        scientific = {"hypothesis", "reviewer", "radiation", "dft", "model", "physics", "kinetics",
                  "classification", "hpo", "active_learning"}
        self.assertTrue(all(roles[role] == "claude-opus-amazon" for role in scientific))
        self.assertTrue(all(roles[role] == "claude-haiku-amazon" for role in ("setup", "scf_tuning")))
        self.assertTrue(all(roles[role] == "muse-spark" for role in ("reporter", "clerk")))
        self.assertEqual(roles["al_shard"], ["muse-spark", "ml4"])
        self.assertEqual(c.data["llm"]["default"], "claude-opus-amazon")
        self.assertIn("finetune_ensemble", c.stages)
        for sid in ("host_properties", "cascades", "defect_neb_mlip", "alloy_elastic", "competing_phases"):
            self.assertIn("mlip_qualification", c.stages[sid].prereqs, sid)
        for sid in ("md_thermal_expansion", "ood_committee"):
            self.assertIn("mlip_qualification", c.stages[sid].prereqs, sid)
        self.assertIn("pka_spectra", c.stages["cascades"].prereqs)
        self.assertNotIn("mlip_qualification", c.stages["finetune"].prereqs)
        # Like Max's tree, the standalone 128-atom test and 1,024-atom SCF are not stages (removed 2026-12-15): the coordinator cannot run them.
        self.assertNotIn("dft_128atom_test", c.stages)
        self.assertNotIn("dft_1024_scf", c.stages)


class AgentSlotsTest(unittest.TestCase):
    def test_configured_limit_is_enforced_and_released(self):
        with tempfile.TemporaryDirectory() as d:
            with state.AgentSlots(Path(d), "hpo", 2):
                with state.AgentSlots(Path(d), "hpo", 2):
                    with self.assertRaisesRegex(state.LockError, "2 concurrent hpo"):
                        with state.AgentSlots(Path(d), "hpo", 2):
                            self.fail("third slot unexpectedly acquired")
            with state.AgentSlots(Path(d), "hpo", 2):
                pass


class HandoffTest(unittest.TestCase):
    def test_load_handoff_exports_only_campaign_runtime_values(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "handoff.env"
            path.write_text("export AL_MODEL_0=/models/member-0\nexport AL_MODEL_1=/models/member-1\n"
                            "export AL_N_SELECT=200\nexport API_TOKEN=do-not-forward\n")
            values = launch._load_handoff(path, dict(os.environ))
            self.assertEqual(values, {"AL_MODEL_0": "/models/member-0", "AL_MODEL_1": "/models/member-1",
                                      "AL_N_SELECT": "200"})


class StageLogTest(unittest.TestCase):
    def test_repeated_stage_launches_keep_both_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            logs = root / "stage-logs"
            command = ["sh", "-c", "printf 'stage output\\n'"]
            with patch.object(launch, "LAUNCHER", command[0]), patch.object(launch.subprocess, "run") as run:
                def emit(_cmd, *, stdout, **_kwargs):
                    stdout.write(f"attempt {run.call_count}\n")
                    return type("Result", (), {"returncode": 0})()

                run.side_effect = emit
                _, first = launch.run_stage(CAMP / "campaign.yaml", "setup", output_dir=root,
                                            execute=False, log_dir=logs)
                _, second = launch.run_stage(CAMP / "campaign.yaml", "setup", output_dir=root,
                                             execute=False, log_dir=logs)
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_text(), "attempt 1\n")
            self.assertEqual(second.read_text(), "attempt 2\n")


class CoordinatorTest(unittest.TestCase):
    def _campaign(self, tmp: Path, scripts: dict[str, int], extra=None, outputs=None) -> Path:
        lines = ["schema_version: '2'", "name: t", "site: lux", "stages:"]
        for sid, (rc, nxt, approval) in scripts.items():
            s = tmp / f"{sid}.sh"
            s.write_text(f"#!/bin/sh\nexit {rc}\n")
            s.chmod(s.stat().st_mode | stat.S_IEXEC)
            lines += [f"  - id: {sid}", f"    script: {s}", f"    required_for_next: {nxt}",
                      f"    compute: {str(approval).lower()}", f"    needs_approval: {str(approval).lower()}", "    uses: []"]
        p = tmp / "campaign.yaml"
        p.write_text("\n".join(lines + (extra or [])) + "\n")
        (tmp / "config").mkdir(exist_ok=True)
        specs = {sid: ({"outputs": (outputs or {})[sid]} if sid in (outputs or {}) else {}) for sid in scripts}
        (tmp / "config" / "stage-agents-lux.yaml").write_text(
            json.dumps({"groups": {"g": {"stages": specs}}, "suspicious_patterns": ["WARNING"]}))
        return p

    def _fake_launch(self, campaign_yaml, sid, *, output_dir, execute, env_extra, log_dir):
        script = graph.load(campaign_yaml).stages[sid].script
        self.calls.append((sid, execute, dict(env_extra or {})))
        log_dir.mkdir(parents=True, exist_ok=True)
        rc = os.system(script) >> 8
        return rc, log_dir / f"{sid}.log"

    def setUp(self):
        self.calls = []
        self._orig = coordinator.launch.run_stage
        coordinator.launch.run_stage = self._fake_launch

    def tearDown(self):
        coordinator.launch.run_stage = self._orig

    def test_order_blocking_and_approval(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            camp = self._campaign(tmp, {"a": (0, "[b, c]", False), "b": (3, "[]", False), "c": (0, "[]", True)})
            out = tmp / "out"
            rows = dict((r[0], r[1]) for r in coordinator.tick(camp, out, use_llm=False))
            self.assertEqual(rows, {"a": "done", "b": "blocked_upstream", "c": "awaiting_approval"})
            # No approval: c is planned again, never executed.
            coordinator.tick(camp, out, use_llm=False)
            self.assertFalse(any(sid == "c" and ex for sid, ex, _ in self.calls))
            ap = out / "agents" / "approvals"
            ap.mkdir(parents=True)
            (ap / "c.yaml").write_text(f"scope: c\napproved_by: owner\napproved_on: {dt.date.today()}\n"
                                       f"expires: {dt.date.today() + dt.timedelta(days=1)}\naccount: lrn130\nmax_node_hours: 5\n")
            coordinator.tick(camp, out, use_llm=False)
            sid, ex, env = self.calls[-1]
            self.assertEqual((sid, ex, env["MATSIM_MAX_NODE_HOURS"], env["ACCOUNT"]), ("c", True, "5", "lrn130"))

    def test_failed_stage_halts_and_dependents_wait(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            camp = self._campaign(tmp, {"a": (5, "[b]", False), "b": (0, "[]", False)})
            rows = dict((r[0], r[1]) for r in coordinator.tick(camp, tmp / "out", use_llm=False))
            self.assertEqual(rows, {"a": "blocked_decision", "b": "waiting"})

    def test_exploratory_policy_bypasses_only_failed_qualification(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            camp = self._campaign(
                tmp,
                {"mlip_qualification": (1, "[physics]", False), "physics": (0, "[]", False)},
                extra=["execution_policy:", "  allow_unqualified_mlip: true"],
            )
            text = camp.read_text()
            text = text.replace("  - id: physics\n", "  - id: physics\n", 1)
            position = text.index("  - id: physics\n")
            text = text[:position] + text[position:].replace("    uses: []", "    uses: [mlip]", 1)
            camp.write_text(text)
            campaign = graph.load(camp)
            out = tmp / "out"
            state.State(out).record("mlip_qualification", state="failed", exit_code=1)
            stage_agents.Reviews(out).put({"stage": "mlip_qualification", "verdict": "failed"})
            self.assertEqual(coordinator.ready(campaign, state.State(out), "physics"), (True, ""))
            campaign.data["execution_policy"]["allow_unqualified_mlip"] = False
            ready, reason = coordinator.ready(campaign, state.State(out), "physics")
            self.assertFalse(ready)
            self.assertIn("mlip_qualification", reason)

    def test_tick_runs_producers_before_earlier_declared_consumers(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            camp = self._campaign(tmp, {"consumer": (0, "[]", False), "producer": (0, "[consumer]", False)})
            rows = [row[0] for row in coordinator.tick(camp, tmp / "out", use_llm=False)]
            self.assertEqual(rows, ["producer", "consumer"])

    def test_cpu_stage_executes_in_live_tick_but_not_plan_only(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            camp = self._campaign(tmp, {"cpu": (0, "[]", False)})
            out = tmp / "out"
            coordinator.tick(camp, out, plan_only=True, use_llm=False)
            self.assertEqual(state.State(out).stage("cpu")["state"], "planned")
            self.assertFalse(self.calls[-1][1])
            coordinator.tick(camp, out, use_llm=False)
            self.assertTrue(self.calls[-1][1])
            self.assertEqual(state.State(out).stage("cpu")["state"], "done")

    def test_submitted_job_waits_for_sacct_before_stage_completion(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            coordinator._record_job(out, "train", ["123456"])
            with patch("campaign_agents.coordinator.subprocess.run") as run:
                run.return_value.returncode = 0
                run.return_value.stdout = "RUNNING|10|2\n"
                status, _ = coordinator._poll_jobs(out, "train")
                self.assertEqual(status, "running")
                self.assertFalse((out / "agents/performance/slurm/train/123456.json").exists())
                run.return_value.stdout = "COMPLETED|120|2\n"
                status, _ = coordinator._poll_jobs(out, "train")
                self.assertEqual(status, "completed")
                timing = json.loads((out / "agents/performance/slurm/train/123456.json").read_text())
                self.assertEqual(timing["allocations"][0]["wall_seconds"], 120)
                self.assertAlmostEqual(timing["node_hours"], 240 / 3600)
                run.return_value.stdout = "TIMEOUT|120|2\n"
                status, _ = coordinator._poll_jobs(out, "train")
                self.assertEqual(status, "failed")

    def test_al_stage_repeats_only_when_agent_requests_another_cycle(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            camp = self._campaign(tmp, {"active_learning": (0, "[]", False)})
            out = tmp / "out"
            (out / "agents" / "al-agent").mkdir(parents=True)
            (out / "agents" / "al-agent" / "next-cycle.env").write_text("export AL_DECISION=grow\n")
            stage_state = state.State(out)
            stage_state.record("active_learning", state="done", exit_code=0)
            campaign = graph.load(camp)
            self.assertEqual(coordinator._tick(camp, out, plan_only=True, use_llm=False)[0][1], "planned")
            (out / "agents" / "al-agent" / "next-cycle.env").write_text("export AL_DECISION=stop\n")
            self.assertEqual(coordinator.ready(campaign, state.State(out), "active_learning"), (True, ""))

    def test_submission_log_parses_all_job_ids(self):
        self.assertEqual(coordinator._submitted_job_ids("submitted job 123456\nsubmitted: 123457\n"),
                         ["123456", "123457"])

    def test_reviewer_holds_dependents_clerk_drafts_and_reporter_writes(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            out = tmp / "out"
            camp = self._campaign(tmp, {"a": (0, "[b]", True), "b": (0, "[]", False), "c": (0, "[]", True)},
                                  outputs={"a": ["a-result.json"]})
            coordinator.tick(camp, out, use_llm=False)
            self.assertTrue((out / "agents" / "approval-requests" / "a.yaml").is_file())
            self.assertFalse((out / "agents" / "approvals" / "a.yaml").exists())  # the clerk never approves
            ap = out / "agents" / "approvals"
            ap.mkdir(parents=True)
            (ap / "a.yaml").write_text(f"scope: a\napproved_by: owner\napproved_on: {dt.date.today()}\n"
                                       f"expires: {dt.date.today() + dt.timedelta(days=1)}\naccount: lrn130\nmax_node_hours: 5\n")
            rows = dict((r[0], r[1:]) for r in coordinator.tick(camp, out, use_llm=False))  # a executes; its output is missing
            self.assertEqual(rows["a"][0], "done")
            self.assertIn("failed", rows["a"][1])
            rows = dict((r[0], r[1:]) for r in coordinator.tick(camp, out, use_llm=False))
            self.assertEqual(rows["b"][0], "waiting")
            self.assertIn("held by the reviewer", rows["b"][1])
            logs = out / "agents" / "logs"
            self.assertTrue({"coordinator", "g", "reviewer", "clerk", "reporter"} <= {p.name for p in logs.iterdir()})
            rv = json.loads((logs / "reviewer" / "cycle-002" / "log.jsonl").read_text().splitlines()[0])
            self.assertEqual(rv["decision"]["outcome"], "hold dependents")
            self.assertIn("output missing: a-result.json", rv["decision"]["reason"])
            self.assertIn("| a | done | failed |", (out / "agents" / "report.md").read_text())


class ApprovalTest(unittest.TestCase):
    def test_expired_wrong_scope_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            ap = out / "agents" / "approvals"
            ap.mkdir(parents=True)
            (ap / "x.yaml").write_text("scope: y\napproved_by: o\napproved_on: 2026-12-01\nexpires: 2099-01-01\naccount: a\nmax_node_hours: 8\n")
            with self.assertRaises(approvals.ApprovalError):
                approvals.load(out, "x")
            (ap / "x.yaml").write_text("scope: x\napproved_by: o\napproved_on: 2026-12-01\nexpires: 2026-12-02\naccount: a\nmax_node_hours: 8\n")
            with self.assertRaises(approvals.ApprovalError):
                approvals.load(out, "x", today=dt.date(2026, 12, 8))
            (ap / "x.yaml").write_text("scope: x\napproved_by: o\napproved_on: 2026-12-01\nexpires: 2099-01-01\naccount: a\nmax_node_hours: 8\n")
            appr = approvals.load(out, "x")
            led = approvals.Ledger(out)
            led.reserve(appr, "j1", 4)
            led.reserve(appr, "j2", 4)
            with self.assertRaises(approvals.ApprovalError):
                led.reserve(appr, "j3", 1)
            led.consume("x", "j1", 1.5)
            self.assertAlmostEqual(led.used("x"), 5.5)
            led.reserve(appr, "j3", 2)

    def test_reconcile_sacct_aggregates_jobs_against_exact_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "agents" / "approvals").mkdir(parents=True)
            (out / "agents" / "approvals" / "envelope.yaml").write_text(
                f"scope: envelope\napproved_by: owner\napproved_on: {dt.date.today()}\n"
                f"expires: {dt.date.today() + dt.timedelta(days=2)}\naccount: lrn130\nmax_node_hours: 100\n")
            (out / "agents" / "approvals" / "finetune_ensemble.yaml").write_text(
                f"scope: finetune_ensemble\napproved_by: owner\napproved_on: {dt.date.today()}\n"
                f"expires: {dt.date.today() + dt.timedelta(days=2)}\naccount: lrn130\nmax_node_hours: 20\n")
            auth = approvals.Authority(out)
            auth.reserve("finetune_ensemble", "reserve-1", 8)
            with patch("campaign_agents.approvals.subprocess.run") as run:
                run.side_effect = [
                    type("R", (), {"stdout": "7200|1\n", "returncode": 0})(),
                    type("R", (), {"stdout": "7200|1\n", "returncode": 0})(),
                ]
                actual = auth.reconcile_job("finetune_ensemble", "reserve-1", sacct_job=["10001", "10002"])
            self.assertEqual(actual, 4.0)
            self.assertEqual(auth.ledger.used("finetune_ensemble"), 4.0)
            self.assertEqual(auth.ledger.used("envelope"), 4.0)


class SearchTest(unittest.TestCase):
    def test_spaces_load_and_fixed_settings_are_rejected(self):
        hp = search.load_space(CAMP / "config" / "finetune-hpo-lux.yaml")
        self.assertIn("stress_weight", hp.knobs)
        self.assertEqual(hp.default()["stress_weight"], 1.0)
        with self.assertRaises(ValueError):
            hp.validate({"conv_thr": 1e-6})
        with self.assertRaises(ValueError):
            hp.validate({"AL_MIN_UNC": 0.05})
        self.assertEqual(hp.validate({"lr": 5.0})["lr"], 1e-3)  # clamped to the bound
        pts = hp.space_filling(8, seed=1)
        self.assertEqual(len(pts), 8)
        for p in pts:
            hp.validate(p)
        scf = search.load_space(CAMP / "config" / "scf-tuning-lux.yaml")
        self.assertEqual(set(scf.knobs), {"mixing_beta", "mixing_ndim"})
        self.assertEqual(scf.default(), {"mixing_beta": 0.1, "mixing_ndim": 12})

    def test_forbidden_key_in_a_space_file_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.yaml"
            p.write_text("search:\n  conv_thr: {kind: log, low: 1e-10, high: 1e-6}\n")
            with self.assertRaises(ValueError):
                search.load_space(p)


PW_IN = """&CONTROL
  calculation = 'scf'
/
&SYSTEM
  ecutwfc = 180
/
&ELECTRONS
  conv_thr = 1.0d-9
  mixing_beta = 0.1
  electron_maxstep = 200
/
ATOMIC_SPECIES
"""


def _pw_out(energy, iters, wall, converged=True, force=0.001):
    tail = (f"     convergence has been achieved in {iters:5d} iterations\n" if converged else
            "     convergence NOT achieved after 300 iterations: stopping\n")
    return (f"     number of atoms/cell      =            2\n!    total energy              =   {energy:.8f} Ry\n{tail}"
            f"     atom    1 type  1   force =     {force:.8f}    0.00000000    0.00000000\n"
            f"     atom    2 type  1   force =    -{force:.8f}    0.00000000    0.00000000\n"
            f"     PWSCF        :   1m10.00s CPU   {wall}s WALL\n\n   JOB DONE.\n")


class SCFTuningTest(unittest.TestCase):
    def test_trial_input_keeps_conv_thr_and_changes_only_mixing(self):
        out = scf_tuning.render_trial(PW_IN, {"mixing_beta": 0.2, "mixing_ndim": 10}, 400)
        self.assertIn("conv_thr = 1.0d-9", out)
        self.assertIn("mixing_beta = 0.2", out)
        self.assertIn("mixing_ndim = 10", out)
        self.assertIn("electron_maxstep = 400", out)
        self.assertNotIn("electron_maxstep = 200", out)
        self.assertIn("ecutwfc = 180", out)
        with self.assertRaises(ValueError):
            scf_tuning.render_trial(PW_IN.replace("1.0d-9", "1.0d-6"), {"mixing_beta": 0.2, "mixing_ndim": 10}, 400)

    def test_best_rejects_non_converged_and_different_state_and_needs_speedup(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            agent = scf_tuning.SCFTuning(CAMP, out)
            agent.cfg["groups"]["t054"]["frames"] = ["f0"]
            tr = agent.trials("t054")
            cases = [
                ({"mixing_beta": 0.1, "mixing_ndim": 12}, _pw_out(-100.0, 40, 100.0)),    # baseline
                ({"mixing_beta": 0.2, "mixing_ndim": 12}, _pw_out(-100.0, 25, 60.0)),     # faster, same state
                ({"mixing_beta": 0.3, "mixing_ndim": 12}, _pw_out(-100.0, 20, 40.0, converged=False)),
                ({"mixing_beta": 0.25, "mixing_ndim": 12}, _pw_out(-100.01, 20, 30.0)),   # different SCF state
            ]
            for tid, (cfg, text) in enumerate(cases):
                f = out / "scf-tuning" / "t054" / f"trial-{tid}" / "frame-0"
                f.mkdir(parents=True)
                (f / "pw.out").write_text(text)
                tr.add({"trial": tid, "config": cfg, "status": "submitted", "reason": "t"})
            self.assertEqual(agent.collect("t054"), 4)
            rec = agent.best("t054")
            self.assertTrue(rec["adopt"])
            self.assertEqual(rec["recommended"]["mixing_beta"], 0.2)
            self.assertEqual(rec["recommended"]["electron_maxstep"], 100)  # max(floor 100, ceil(1.3 * 25))
            why = {r["config"]["mixing_beta"]: r["rejected_because"] for r in rec["trials"]}
            self.assertIn("a frame did not converge", why[0.3])
            self.assertTrue(any("energy differs" in w for w in why[0.25]))
            self.assertEqual(rec["conv_thr"], 1e-9)


class HPOTest(unittest.TestCase):
    def test_inconclusive_search_retains_existing_checkpoint(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            model = out / "incumbent"
            model.mkdir()
            (model / "ft_model.pk").write_text("checkpoint")
            handoff = out / "branch-update/finetune/handoff.env"
            handoff.parent.mkdir(parents=True)
            handoff.write_text(f"export MATSIM_HYDRAGNN_LOGDIR={model}\nexport MATSIM_HYDRAGNN_CHECKPOINT=ft_model.pk\n")
            log = out / "hpo.log"
            log.write_text("no re-runs needed")
            with mock.patch.object(launch, "run_stage", return_value=(0, log)):
                jobs, note = coordinator._advance_hpo(CAMP / "campaign.yaml", out, {})
            self.assertEqual(jobs, [])
            self.assertIn("retained", note)
            self.assertEqual((out / "finetune-hpo/best.env").read_text(), handoff.read_text())
            self.assertEqual(json.loads((out / "finetune-hpo/selection.json").read_text())["decision"], "retain_incumbent")

    def test_first_batch_has_baseline_and_winner_needs_seeds_and_margin(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            agent = hpo.HPO(CAMP, out, out / "data", out / "init")
            batch = agent.next_batch(campaign_data=None, use_llm=False)
            self.assertEqual(len(batch), 8)
            self.assertEqual(batch[0]["config"], agent.space.default())
            base, cand = agent.space.default(), dict(agent.space.default(), lr=1e-5)
            rows = [(base, 0, 0.100), (cand, 0, 0.080)]
            for tid, (cfg, seed, val) in enumerate(rows):
                agent.trials.add({"trial": tid, "config": cfg, "seed": seed, "status": "submitted", "reason": "t"})
                log = out / "finetune-hpo" / "models" / f"train-t{tid}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_text(f"INFO x: Best epoch 50/60: val={val} (restored for save)\n")
            self.assertEqual(agent.collect(), 2)
            rec = agent.best()
            self.assertFalse(rec["confirmed"])  # one seed only
            self.assertFalse((out / "finetune-hpo" / "best.env").exists())
            self.assertEqual({(json.dumps(r["config"], sort_keys=True), r["seed"]) for r in agent.reruns()} >=
                             {(json.dumps(cand, sort_keys=True), 1), (json.dumps(cand, sort_keys=True), 2)}, True)
            for tid, (seed, val) in enumerate([(1, 0.082), (2, 0.081)], start=2):
                agent.trials.add({"trial": tid, "config": cand, "seed": seed, "status": "done",
                                  "metrics": {"best_val_loss": val}})
            rec = agent.best()
            self.assertTrue(rec["confirmed"])
            best_env = (out / "finetune-hpo" / "best.env").read_text()
            self.assertIn("FT_LR=1e-05", best_env)
            self.assertIn("MATSIM_HYDRAGNN_LOGDIR=", best_env)
            self.assertIn("model-t", best_env)


def _trainer_log(vals, terms_at, best, serialized=False):
    """A trainer log: per-epoch val losses, per-term RMSE lines at the given epochs, and the best-epoch line."""
    lines = ["srun: Job 1 step creation temporarily disabled, retrying (Requested nodes are busy)"] if serialized else []
    for e, v in enumerate(vals, start=1):
        lines.append(f"INFO t: Epoch {e}/{len(vals)}: train={v} val={v}")
        if e in terms_at:
            en, f, s, m = terms_at[e]
            lines.append(f"INFO t: Epoch {e}/{len(vals)} terms: val energy=1 (rmse {en} meV/atom) forces=1 "
                         f"(rmse {f} eV/A) stress=1 (rmse {s} GPa) moments=1 (rmse {m} muB)")
    lines.append(f"INFO t: Best epoch {best}/{len(vals)}: val={vals[best - 1]} (restored for save)")
    return "\n".join(lines) + "\n"


class ShardAgentTest(unittest.TestCase):
    TIERS = [54, 128, 250, 432, 1024]
    PYRAMID = {54: 400, 128: 250, 250: 150, 432: 120, 1024: 80}

    def _plan(self, n):
        return {"shards": [{"shard_id": f"T{i // 10:02d}-A{i % 10:02d}", "temperature_K": 1273.15,
                            "tiers": [{"tier_sites": t, "max_dft_labels": self.PYRAMID[t]} for t in self.TIERS]}
                           for i in range(n)]}

    def test_bounds_reject_bad_replies(self):
        from campaign_agents import al_shard
        ok = {"decision": "continue", "labels_per_tier": {"54": 400, "128": 250, "250": 150, "432": 120, "1024": 80}}
        self.assertEqual(sum(al_shard.validate(ok, self.TIERS, 1000, 40).values()), 1000)
        self.assertEqual(al_shard.validate({"decision": "stop"}, self.TIERS, 1000, 40), {})
        for bad, msg in [({**ok, "labels_per_tier": {**ok["labels_per_tier"], "1024": 10}}, "floor"),
                         ({**ok, "labels_per_tier": {**ok["labels_per_tier"], "54": 900}}, "exceeds"),
                         ({**ok, "labels_per_tier": {"54": 100, "128": 150, "250": 200, "432": 250, "1024": 300}},
                          "pyramid"),
                         ({**ok, "labels_per_tier": {"54": 10}}, "cover exactly")]:
            with self.assertRaisesRegex(ValueError, msg):
                al_shard.validate(bad, self.TIERS, 1000, 40)

    def test_two_hundred_shard_agents_run_concurrently_and_resume(self):
        from campaign_agents import al_shard
        calls = []

        def fake(_data, role, _system, user, **_kw):
            calls.append(json.loads(user)["shard"])
            return {"decision": "continue", "pillars": ["P11"],
                    "labels_per_tier": {"54": 360, "128": 240, "250": 160, "432": 120, "1024": 120}}

        with tempfile.TemporaryDirectory() as d, patch("campaign_agents.llm.propose_json", side_effect=fake):
            out = Path(d)
            kw = dict(cycle=2, output_dir=out, campaign_dir=CAMP, campaign_data={}, budget=1000, floor=40,
                      max_concurrent=16, use_llm=True)
            r = al_shard.run_cycle(self._plan(200), {}, **kw)
            self.assertEqual((r["ran_now"], r["decisions"]), (200, {"llm/continue": 200}))
            self.assertEqual(len(set(calls)), 200)
            self.assertEqual(al_shard.run_cycle(self._plan(200), {}, **kw)["ran_now"], 0)
            self.assertTrue((out / "agents" / "al-shards.sqlite").is_file())
            with patch("campaign_agents.llm.propose_json", return_value={"decision": "stop", "pillars": ["P6"]}):
                r1 = al_shard.run_cycle(self._plan(3), {}, **{**kw, "cycle": 1})
            self.assertEqual(r1["decisions"], {"planned pyramid/continue": 3})

    def test_rejected_reply_falls_back_to_the_planned_pyramid(self):
        from campaign_agents import al_shard
        bad = {"decision": "continue", "labels_per_tier": {"54": 1000, "128": 0, "250": 0, "432": 0, "1024": 0}}
        with patch("campaign_agents.llm.propose_json", return_value=bad):
            row = al_shard.decide(self._plan(1)["shards"][0], {}, budget=1000, floor=40, campaign_data={},
                                  campaign_dir=CAMP, use_llm=True)
        self.assertEqual(row["source"], "planned pyramid")
        self.assertIn("floor", row["reason"])
        self.assertEqual(row["labels_per_tier"], {str(t): n for t, n in self.PYRAMID.items()})


    def test_collect_decide_apply_closes_the_loop(self):
        import yaml as _y
        from campaign_agents import al_shard
        plan = {"shards": [{"shard_id": sid, "temperature_K": 1273.15, "tiers": [
            {"tier_sites": t, "max_dft_labels": self.PYRAMID[t], "run_dir": f"{sid}/t{t}/run",
             "config_file": f"{sid}/t{t}/al-run.yaml"}
            for t in self.TIERS]} for sid in ("T00-A00", "T00-A01")]}
        split = {"54": 300, "128": 250, "250": 200, "432": 150, "1024": 100}
        with tempfile.TemporaryDirectory() as d:
            fan, out = Path(d) / "fan", Path(d) / "out"
            for s in plan["shards"]:
                for t in s["tiers"]:
                    (fan / t["run_dir"] / "iteration_000").mkdir(parents=True)
                    (fan / t["run_dir"] / "iteration_000" / "state.json").write_text(
                        json.dumps({"iteration": 0, "status": "complete", "n_dft_converged": 7, "score_max": 0.3}))
                    (fan / t["config_file"]).write_text(_y.safe_dump({"loop": {"max_dft_calculations": 200},
                                                                      "vars": {"AL_MAX_DFT": "200"}}))
            obs = al_shard.collect(plan, fan)
            self.assertEqual(obs["T00-A00"]["tiers"]["1024"]["n_dft_converged"], 7)
            replies = {"T00-A00": {"decision": "continue", "labels_per_tier": split, "pillars": ["P11"]},
                       "T00-A01": {"decision": "stop", "pillars": ["P6"]}}
            with patch("campaign_agents.llm.propose_json",
                       side_effect=lambda *_a, **_k: replies[json.loads(_a[3])["shard"]]):
                al_shard.run_cycle(plan, obs, cycle=2, output_dir=out, campaign_dir=CAMP, campaign_data={},
                                   budget=1000, floor=40, max_concurrent=2, use_llm=True)
            self.assertEqual(al_shard.apply(plan, fan, out, 2), {"cycle": 2, "applied": 1, "stopped": 1})
            cfg = _y.safe_load((fan / "T00-A00/t1024/al-run.yaml").read_text())
            self.assertEqual((cfg["loop"]["max_dft_calculations"], cfg["vars"]["AL_MAX_DFT"]), (100, "100"))
            self.assertTrue((fan / "T00-A01/t54/.stop").is_file())
            self.assertFalse((fan / "T00-A00/t54/.stop").exists())


class HPOAgentsTest(unittest.TestCase):
    def test_ten_hpo_agents_each_call_the_llm_without_duplicates(self):
        seen = []

        def fake(space, trials, *, agent, exclude, n, **_kw):
            seen.append((agent["agent_id"], len(exclude)))
            cfg = space.default() | {"lr": 1e-5 * (len(seen))}
            return [{"config": space.validate(cfg), "reason": agent["focus"], "agent": agent["agent_id"]}]

        with tempfile.TemporaryDirectory() as d, patch.object(search, "llm_batch", side_effect=fake):
            agent = hpo.HPO(CAMP, Path(d), Path(d) / "data", Path(d) / "init")
            picks = agent._agent_proposals({"active_learning": {"hpo_agents": 10}}, 8)
        self.assertEqual([a for a, _ in seen], [f"hpo-{i:02d}" for i in range(10)])
        self.assertEqual([n for _, n in seen], list(range(10)))
        self.assertEqual(len(picks), 8)
        self.assertEqual(len({json.dumps(p["config"], sort_keys=True) for p in picks}), 8)


class GpuWrapperOptInTest(unittest.TestCase):
    """Provisional-decision-3 (final, user): Studio's Omnistat policy is the default; Max's gpu_telemetry_job.sh is opt-in (AI4S_GPU_WRAPPER=1)."""

    def _submit_cmd(self, env):
        from types import SimpleNamespace
        seen = []

        def fake_run(cmd, **_kw):
            seen.append(cmd)
            return SimpleNamespace(stdout="123\n", returncode=0)

        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, env, clear=False), \
                patch.object(hpo.approvals, "Authority") as auth, patch.object(hpo.subprocess, "run", side_effect=fake_run):
            auth.return_value.resolve.return_value = SimpleNamespace(account="acct")
            agent = hpo.HPO(CAMP, Path(d), Path(d) / "data", Path(d) / "init")
            agent.submit([{"config": agent.space.default(), "seed": 0, "reason": "t"}], dry_run=False)
        return seen[0]

    def test_hpo_submit_has_no_wrapper_by_default_and_has_it_when_opted_in(self):
        os.environ.pop("AI4S_GPU_WRAPPER", None)
        off = self._submit_cmd({"BUDGET_RESERVED": "1"})
        self.assertFalse(any(c.endswith("gpu_telemetry_job.sh") for c in off))
        self.assertEqual(off[-1], str(hpo.HPO(CAMP, Path("/tmp/x"), Path("/tmp/x/d"), Path("/tmp/x/i")).job))
        on = self._submit_cmd({"BUDGET_RESERVED": "1", "AI4S_GPU_WRAPPER": "1"})
        self.assertEqual(on[-2].rsplit("/", 1)[-1], "gpu_telemetry_job.sh")

    def test_shell_submitters_only_use_the_wrapper_behind_the_opt_in(self):
        repo = Path(__file__).resolve().parents[3]
        for rel, guard in (("tools/hpc/campaign_launch.sh", 'AI4S_GPU_WRAPPER:-0}" != 1'),
                           ("campaigns/w-alloy-lux/stages/active_learning_fanout.sh", 'AI4S_GPU_WRAPPER:-0}" != 1')):
            text = (repo / rel).read_text()
            self.assertIn(guard, text, rel)
            lines = [ln for ln in text.splitlines() if "gpu_telemetry_job.sh" in ln]
            self.assertEqual(len(lines), 1, rel)
            self.assertIn("||", lines[0], f"{rel}: the wrapper path must sit on the opt-in line")


class HypothesisLevelTest(unittest.TestCase):
    def test_twenty_hypotheses_allow_seven_elements_and_subsets(self):
        from campaign_agents import hypotheses

        rows = [{"composition": {"W": 0.5 + index / 100, "Ti": 0.5 - index / 100}}
                for index in range(18)]
        rows += [{"composition": {"Ta": 0.5, "V": 0.5}},
                 {"composition": {element: 1 / 7 for element in hypotheses.SPECIES}}]
        result = hypotheses.validate(rows, 20)
        self.assertEqual(result[-1]["hypothesis_id"], "H19")
        self.assertEqual(set(result[0]["composition"]), {"W", "Ti"})
        self.assertNotIn("W", result[-2]["composition"])
        self.assertEqual(set(result[-1]["composition"]), set(hypotheses.SPECIES))
        self.assertEqual(graph.load(CAMP / "campaign.yaml").data["active_learning"]["hypotheses_per_cycle"], 20)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            hypotheses.validate([rows[0], {"composition": dict(rows[0]["composition"], Mo=0)}], 2)
        self.assertEqual(hypotheses.validate([{"composition": {"W": 1}}], 1)[0]["composition"], {"W": 1.0})
        for composition in ({"Ta": 1}, {"W": 0.5, "Ni": 0.5}, {"W": float("nan"), "Ti": 0.5}):
            with self.assertRaises(ValueError):
                hypotheses.validate([{"composition": composition}], 1)

    def test_reviewed_armour_initial_portfolio(self):
        from campaign_agents import hypotheses
        campaign = yaml.safe_load((CAMP / "campaign.yaml").read_text())
        with patch("campaign_agents.llm.propose_json") as request:
            rows = hypotheses.propose(campaign, CAMP, 20, [])
        request.assert_not_called()
        self.assertEqual(len(rows), 20)
        self.assertTrue(all(row["composition"]["W"] >= 0.85 for row in rows[:12]))
        self.assertTrue(all(row["composition"]["W"] >= 0.60 for row in rows[12:16]))
        self.assertEqual(rows[16]["composition"], {"W": 1.0})
        self.assertAlmostEqual(rows[18]["composition"]["W"], 2 / 3)
        self.assertNotIn("Cr", rows[18]["composition"])
        self.assertEqual(rows[19]["composition"]["Ti"], rows[17]["composition"]["Hf"])

    def test_armour_followup_preserves_controls_and_rejects_low_w(self):
        from campaign_agents import hypotheses
        campaign = yaml.safe_load((CAMP / "campaign.yaml").read_text())
        rows = hypotheses.propose(campaign, CAMP, 20, [])
        with patch("campaign_agents.llm.propose_json", return_value={"hypotheses": rows}):
            followup = hypotheses.propose(campaign, CAMP, 20, [{"cycle": 1}])
        self.assertEqual([row["composition"] for row in followup[16:]],
                         [row["composition"] for row in rows[16:]])
        rows[0] = {"composition": {"W": 0.1, "Ta": 0.9}}
        with patch("campaign_agents.llm.propose_json", return_value={"hypotheses": rows}):
            with self.assertRaisesRegex(ValueError, "85 at% W"):
                hypotheses.propose(campaign, CAMP, 20, [{"cycle": 1}])

    H = [{"composition": {"W": 0.625, "Ta": 0.125, "Cr": 0.0625, "V": 0.09375, "Hf": 0.03125, "Mo": 0.0625}},
         {"composition": {"W": 0.594, "Ta": 0.125, "Cr": 0.094, "V": 0.094, "Hf": 0.031, "Mo": 0.062}}]

    def test_branches_run_concurrently_and_scores_feed_the_next_cycle(self):
        from campaign_agents import hypotheses
        seen_env, prompts = [], []

        def fake_tick(_camp, out, *, use_llm, env_extra):
            seen_env.append(env_extra)
            (out / "material-classification").mkdir(parents=True, exist_ok=True)
            (out / hypotheses.SCORE).write_text(json.dumps({"risk": 40, "alloy": env_extra["ALLOY_ID"]}))
            proposed = json.loads(env_extra["ALLOY_COMPOSITION_JSON"])
            species = list(proposed)
            raw = [proposed[element] * 1024 for element in species]
            counts = [int(value) for value in raw]
            for index in sorted(range(len(raw)), key=lambda index: -(raw[index] - counts[index]))[:1024 - sum(counts)]:
                counts[index] += 1
            realized = dict(zip(species, [count / 1024 for count in counts], strict=True))
            (out / "alloy-config").mkdir(parents=True, exist_ok=True)
            (out / "alloy-config/alloy-sro-six-element.yaml").write_text(
                yaml.safe_dump({"species": species, "mc_composition": list(realized.values())}))
            (out / "radiation/demo-sector").mkdir(parents=True, exist_ok=True)
            (out / hypotheses.DAMAGE).write_text(json.dumps({
                "armour_composition": realized,
                "armour_nrt_dpa_per_fpy": 3.6, "armour_nrt_dpa_per_s": 1.14e-7,
                "seeds": 1, "note": "NRT estimate"}))
            return [("material_classification", "done", "")]

        def fake_llm(_data, role, _system, user, **_kw):
            prompts.append((role, json.loads(user)))
            return {"hypotheses": self.H, "pillars": ["P12"]}

        with tempfile.TemporaryDirectory() as d, patch.object(coordinator, "tick", side_effect=fake_tick), \
                patch("campaign_agents.llm.propose_json", side_effect=fake_llm):
            root = Path(d)
            initial = hypotheses.validate(self.H, 2)
            r = hypotheses.advance(CAMP / "campaign.yaml", root,
                                   campaign_data={"active_learning": {"max_hypothesis_cycles": 3}},
                                   count=2, max_concurrent=2,
                                   use_llm=True, initial=initial)
            self.assertEqual(sorted(r["branches"]), ["H00", "H01"])
            self.assertEqual(r["opened_cycle"], 2)
            self.assertEqual({e["ALLOY_ID"] for e in seen_env}, {"H00", "H01"})
            self.assertEqual(set(json.loads(seen_env[0]["ALLOY_COMPOSITION_JSON"])), set(self.H[0]["composition"]))
            role, payload = prompts[-1]
            self.assertEqual(role, "hypothesis")
            self.assertEqual(sorted(payload["history"][0]["scores"]), ["H00", "H01"])
            score = payload["history"][0]["scores"]["H00"]
            self.assertEqual(score["material_classification"]["risk"], 40)
            self.assertEqual(score["armour_damage"]["armour_nrt_dpa_per_fpy"], 3.6)
            self.assertNotEqual(payload["history"][0]["scores"]["H01"]["realized_composition"]["W"], self.H[1]["composition"]["W"])
            link = root / "hypotheses/cycle-001/H00/run/agents/ledger.jsonl"
            self.assertTrue(link.is_symlink() and link.resolve() == (root / "agents/ledger.jsonl").resolve())
            self.assertTrue((root / "hypotheses/cycle-002/H01/hypothesis.json").is_file())


class OperationsAndModelRegistryTest(unittest.TestCase):
    def test_operations_agent_can_only_pause_new_submissions_for_one_hour(self):
        from campaign_agents import operations
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "ops-digest.json").write_text('{"budget":{"used_or_reserved":3}}')
            reply = {"action": "pause_submissions", "reason": "repeated failures", "pillars": ["P5"]}
            with patch("campaign_agents.llm.propose_json", return_value=reply) as call:
                row = operations.review({}, root, CAMP)
            self.assertEqual(row["action"], "pause_submissions")
            self.assertGreater((dt.datetime.fromisoformat(row["expires_at"]) -
                                dt.datetime.fromisoformat(row["created_at"])).total_seconds(), 3500)
            self.assertEqual(operations.current_decision(root)["action"], "pause_submissions")
            self.assertIsNone(operations.review({}, root, CAMP))
            self.assertEqual(call.call_count, 1)
            (root / "ops-digest.json").write_text('{"budget":{"used_or_reserved":4}}')
            with patch("campaign_agents.llm.propose_json", return_value={"action": "approve_budget", "pillars": ["P5"]}):
                row = operations.review({}, root, CAMP)
            self.assertEqual(row["action"], "continue")

    def test_submit_limit_pause_lifts_when_the_queue_has_headroom(self):
        from campaign_agents import operations
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "ops-digest.json").write_text('{"errors": ["sbatch: error: AssocMaxSubmitJobLimit"]}')
            reply = {"action": "pause_submissions", "reason": "submit limit", "pillars": ["P5"]}
            with patch("campaign_agents.llm.propose_json", return_value=reply):
                row = operations.review({}, root, CAMP)
            self.assertEqual(row["cause"], "submit_limit")
            self.assertEqual(operations.current_decision(root)["action"], "pause_submissions")
            self.assertEqual(operations.current_decision(root, queue_headroom=True)["action"], "continue")
            self.assertEqual(operations.current_decision(root)["action"], "continue")

    def test_other_pauses_ignore_queue_headroom(self):
        from campaign_agents import operations
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "ops-digest.json").write_text('{"errors": ["SCF diverged"]}')
            reply = {"action": "pause_submissions", "reason": "repeated SCF failures", "pillars": ["P5"]}
            with patch("campaign_agents.llm.propose_json", return_value=reply):
                operations.review({}, root, CAMP)
            self.assertEqual(operations.current_decision(root, queue_headroom=True)["action"], "pause_submissions")

    def _model(self, root, name, payload):
        model = root / name / "models" / "model-mag"
        model.mkdir(parents=True)
        (model / "ft_model.pk").write_bytes(payload)
        (model.parent / "model-ctl").mkdir()
        (model.parent / "model-ctl" / "ft_model.pk").write_bytes(b"ctl-" + payload)
        env = root / name / "candidate.env"
        env.write_text(f"export MATSIM_HYDRAGNN_LOGDIR={model}\nexport MATSIM_HYDRAGNN_CHECKPOINT=ft_model.pk\n")
        return model, env

    def test_promotion_compares_on_the_same_frames_and_keeps_every_replaced_model(self):
        from campaign_agents import models
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "run"
            run = root / "hypotheses/cycle-001/H00/run"
            run.mkdir(parents=True)
            frames = run / "test.extxyz"
            frames.write_text("x")
            qual = run / "qualification.json"
            qual.write_text('{"verdict":{"passed":true},"model_sha256":"abc"}')
            start, _ = self._model(Path(d), "start", b"start")
            rmse = {"start": (10.0, 0.20), "a": (8.0, 0.15), "b": (9.0, 0.30), "c": (6.0, 0.10)}
            seen = []

            def fake(model, _ckpt, path):
                seen.append(path)
                key = archived_key[0] if "archive" in str(model) else Path(model).parents[1].name
                e, f = rmse[key]
                return {"frames": 3, "energy_rmse_meV_per_atom": e, "force_rmse_eV_per_A": f}

            archived_key = [None]
            _, env_a = self._model(Path(d), "a", b"a")
            first = models.promote(run, env_a, qual, comparison_frames=frames, baseline=start, evaluator=fake)
            self.assertTrue(first["promoted"], first)
            archived_key[0] = "a"
            pointer = (root / "models/current-model.env").read_text()
            self.assertIn(str(root / "models/archive"), pointer)
            self.assertTrue((Path(first["archived_model"]).parent / "model-ctl/ft_model.pk").is_file())
            _, env_b = self._model(Path(d), "b", b"b")
            rejected = models.promote(run, env_b, qual, comparison_frames=frames, evaluator=fake)
            self.assertFalse(rejected["promoted"])
            _, env_c = self._model(Path(d), "c", b"c")
            second = models.promote(run, env_c, qual, comparison_frames=frames, evaluator=fake)
            self.assertTrue(second["promoted"])
            self.assertTrue(set(seen) == {frames})
            archive = [p for p in (root / "models/archive").iterdir() if p.is_dir()]
            self.assertEqual(len(archive), 2)  # a (replaced, retained) and c (current)
            self.assertTrue(Path(first["archived_model"], "ft_model.pk").is_file())
            history = [json.loads(x) for x in (root / "models/history.jsonl").read_text().splitlines()]
            self.assertEqual([h["promoted"] for h in history], [True, False, True])
            with self.assertRaisesRegex(ValueError, "comparison_frames"):
                models.promote(run, env_c, qual, evaluator=fake)
            qual.write_text('{"verdict":{"passed":false}}')
            with self.assertRaisesRegex(ValueError, "did not pass"):
                models.promote(run, env_c, qual, comparison_frames=frames, evaluator=fake)

    def test_digest_ignores_errors_before_a_reset(self):
        from campaign_agents import events
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "hypotheses").mkdir()
            events.emit(root, "stage_failed", stage="active_learning", signature="old failure")
            import time
            time.sleep(1.1)
            events.emit(root, "campaign_reset", reason="fixed")
            time.sleep(1.1)
            events.emit(root, "stage_failed", stage="finetune", signature="new failure")
            sigs = {e["signature"] for e in events.build_digest(root)["errors"]}
            self.assertEqual(sigs, {"new failure"})

    def test_label_pool_is_frozen_and_verifies_source_hashes(self):
        from campaign_agents import pool
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = root / "hypotheses/cycle-001/H00/run/al-labels"
            run.mkdir(parents=True)
            labelled = run / "labelled.extxyz"
            labelled.write_text('Lattice="1 0 0 0 1 0 0 0 1"\nW 0 0 0\n')
            import hashlib
            digest = hashlib.sha256(labelled.read_bytes()).hexdigest()
            (run / "manifest.json").write_text(json.dumps({"labelled_sha256": digest, "frames": {"f": {"training": True}}}))
            row = pool.freeze(root, 1)
            self.assertEqual(row["frames"], 1)
            pool.verify(root / "hypotheses/cycle-001/pooled-labels/pool.json")
            with self.assertRaisesRegex(ValueError, "changed after freeze"):
                labelled.write_text("changed")
                pool.verify(root / "hypotheses/cycle-001/pooled-labels/pool.json")

    def test_rounds_follow_the_cycle_rule_and_test_frames_never_train(self):
        try:
            from ase import Atoms
            from ase.calculators.singlepoint import SinglePointCalculator
            from ase.io import write as ase_write
        except ImportError:
            self.skipTest("ase not installed")
        from campaign_agents import pool

        def round_(path, prefix, n):
            path.mkdir(parents=True)
            frames, rows = [], {}
            for i in range(n):
                a = Atoms("W", cell=[3, 3, 3], pbc=True)
                a.calc = SinglePointCalculator(a, energy=-1.0, forces=[[0, 0, 0]])
                a.info["frame_id"] = f"{prefix}-{i:03d}"
                frames.append(a)
                rows[a.info["frame_id"]] = {"training": True, "family": "active_learning"}
            ase_write(path / "labelled.extxyz", frames, format="extxyz")
            (path / "manifest.json").write_text(json.dumps({"frames": rows}))

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            round_(root / "start", "r0", 30)
            for c in (1, 2):
                for b in ("H00", "H01"):
                    (root / f"hypotheses/cycle-{c:03d}/{b}").mkdir(parents=True)
                    round_(root / f"hypotheses/cycle-{c:03d}/{b}/run/al-labels", f"c{c}{b}", 40)
            pool.freeze(root, 1)
            kw = dict(starting_labelled=root / "start/labelled.extxyz", starting_manifest=root / "start/manifest.json")

            def ids(rounds):
                return {f for r in rounds for f in json.loads((Path(r) / "manifest.json").read_text())["frames"]}

            own = ids(pool.training_rounds(root, 2, current_branch="H00", **kw))
            self.assertTrue(any(f.startswith("c1H01") for f in own))     # every branch's earlier cycle
            self.assertTrue(any(f.startswith("c2H00") for f in own))     # its own current cycle
            self.assertFalse(any(f.startswith("c2H01") for f in own))    # never a sibling's current cycle
            start = ids(pool.training_rounds(root, 0, **kw))
            self.assertEqual({f[:2] for f in start}, {"r0"})
            pool.freeze(root, 2)
            rounds = pool.training_rounds(root, 2, **kw)
            self.assertTrue(any(f.startswith("c2H01") for f in ids(rounds)))  # pooled: every branch
            roles = {f: r for rd in rounds for f, r in json.loads((Path(rd) / "manifest.json").read_text())["frames"].items()}
            tests = {f for f, r in roles.items() if r["set"] == "pool-test"}
            self.assertTrue(tests and all(roles[f]["training"] is False for f in tests))
            from ase.io import read
            held = {a.info["frame_id"] for a in read(pool.test_frames(root, 2), index=":")}
            self.assertEqual(held, tests)


class HPOAssessTest(unittest.TestCase):
    def test_score_is_per_term_and_independent_of_the_loss_weights(self):
        start, end = (100.0, 0.6, 5.0, 0.25), (10.0, 0.3, 1.0, 0.05)
        # Same per-term errors, totals on different scales (weights 1 and 10): same score.
        a = hpo.assess(_trainer_log([3.0, 1.0, 0.5], {1: start, 3: end}, 3))
        b = hpo.assess(_trainer_log([30.0, 10.0, 5.0], {1: start, 3: end}, 3))
        self.assertEqual((a[0], b[0]), ("done", "done"))
        self.assertAlmostEqual(a[1]["score"], (0.1 + 0.5 + 0.2 + 0.2) / 4)
        self.assertAlmostEqual(a[1]["score"], b[1]["score"])
        self.assertEqual(a[1]["val_rmse_forces"], 0.3)

    def test_diverged_unstable_and_serialized_runs_are_not_results(self):
        terms = {1: (100.0, 0.6, 5.0, 0.25)}
        self.assertEqual(hpo.assess(_trainer_log([2.6, 3.4, 20.0, 3.3], terms, 1))[0], "diverged")
        status, m = hpo.assess(_trainer_log([3.0, 0.2, 9.0, 0.9], terms, 2))
        self.assertEqual((status, m["spikes"]), ("unstable", 1))
        self.assertEqual(hpo.assess(_trainer_log([3.0, 1.0, 0.5], terms, 3, serialized=True))[0], "serialized")

    def test_rejected_trials_do_not_win(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            agent = hpo.HPO(CAMP, out, out / "data", out / "init")
            base, cand = agent.space.default(), dict(agent.space.default(), lr=1e-4)
            agent.trials.add({"trial": 0, "config": base, "seed": 0, "status": "done", "metrics": {"best_val_loss": 0.1}})
            agent.trials.add({"trial": 1, "config": cand, "seed": 0, "status": "submitted", "reason": "t"})
            log = out / "finetune-hpo" / "models" / "train-t1.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(_trainer_log([2.6, 3.4, 3.3], {1: (100.0, 0.6, 5.0, 0.25)}, 1))
            self.assertEqual(agent.collect(), 1)
            self.assertEqual({r["trial"]: r["status"] for r in agent.trials.all()}, {0: "done", 1: "diverged"})
            self.assertEqual(agent.best()["winner"]["config"], base)

    def test_engine_divergence_error_is_a_diverged_trial(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            agent = hpo.HPO(CAMP, out, out / "data", out / "init")
            agent.trials.add({"trial": 0, "config": agent.space.default(), "seed": 0, "status": "submitted", "reason": "t"})
            log = out / "finetune-hpo" / "models" / "train-t0.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("Traceback (most recent call last):\nRuntimeError: no finite validation loss in 12 epochs "
                           "(last [nan]): the fine-tune diverged; not saving its weights\n")
            self.assertEqual(agent.collect(), 1)
            self.assertEqual(agent.trials.all()[-1]["status"], "diverged")

    def test_every_batch_carries_a_baseline_run(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            agent = hpo.HPO(CAMP, out, out / "data", out / "init")
            agent.trials.add({"trial": 0, "config": agent.space.default(), "seed": 0, "status": "done",
                              "job": "1", "metrics": {"best_val_loss": 0.1}})
            batch = agent.next_batch(campaign_data=None, use_llm=False)
            self.assertEqual(len(batch), 8)
            self.assertEqual((batch[0]["config"], batch[0]["seed"]), (agent.space.default(), 2))


class UQCalibrationTest(unittest.TestCase):
    def test_calibration_retains_structure_statistics(self):
        import numpy as np
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator
        from ase.io import write
        from campaign_agents.__main__ import _uq_scores_errors

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            atoms = Atoms("H", positions=[[0, 0, 0]])
            atoms.calc = SinglePointCalculator(atoms, forces=np.zeros((1, 3)))
            labels = root / "labels.extxyz"
            write(labels, atoms)
            calculators = [SinglePointCalculator(atoms, forces=np.full((1, 3), value))
                           for value in (-0.1, 0.1)]
            evidence = root / "evidence.json"
            with patch("matsim_agents.backends.mlip.calculator.build_ensemble", return_value=calculators), \
                 patch.object(uq_calibration, "ensemble_hash", return_value=("committee", [])), \
                 patch.dict(os.environ, {"HYDRAGNN_DIR": str(root)}):
                scores, errors = _uq_scores_errors(
                    graph.load(CAMP / "campaign.yaml"), [root, root], labels, evidence
                )
            record = json.loads(evidence.read_text())["structures"][0]
            self.assertAlmostEqual(scores[0], 0.1)
            self.assertAlmostEqual(errors[0], 0.1)
            self.assertTrue(np.allclose(record["ensemble"]["mean_forces"], 0))
            self.assertTrue(np.allclose(record["ensemble"]["component_std"], 0.1))

    def test_invalid_calibration_is_rejected(self):
        for scores, errors in (([], []), ([0.1], []), ([float("nan")], [0.1]), ([-0.1], [0.1])):
            with self.assertRaises(ValueError):
                uq_calibration.missed(scores, errors, target=0.02)

    def test_committee_integrity_and_training_health(self):
        import hashlib

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            for name in ("train.extxyz", "validation.extxyz"):
                (source / name).write_text(name)
            digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            ensemble = root / "finetune-ensemble"
            (ensemble / "data").mkdir(parents=True)
            bootstrap = {"source": str(source), "source_sha256": digest(source / "train.extxyz"),
                         "validation_sha256": digest(source / "validation.extxyz")}
            (ensemble / "data/bootstrap.json").write_text(json.dumps(bootstrap))
            models = []
            for member in range(2):
                data = ensemble / "data" / f"member-{member}"
                data.mkdir()
                (data / "train.extxyz").write_text(f"bootstrap-{member}")
                model = ensemble / "models" / f"model-m{member}"
                model.mkdir(parents=True)
                (model / "ft_model.pk").write_text(f"weights-{member}")
                history = {"status": "completed", "best_epoch": 2,
                           "training_health": {"initial_validation_loss": 1.0, "best_validation_loss": 0.5},
                           "checkpoint_key": {"seed": member, "dataset_sha256": digest(data / "train.extxyz"),
                                              "validation_sha256": bootstrap["validation_sha256"],
                                              "gfm_files_sha256": {"ft_model.pk": "initializer"}}}
                (model / "training-history.json").write_text(json.dumps(history))
                models.append(model)
            self.assertEqual(len(uq_calibration.ensemble_hash(models, "ft_model.pk", verify_training=True)[1]), 2)
            for model in models:
                path = model / "training-history.json"
                history = json.loads(path.read_text())
                history["best_epoch"] = 1
                path.write_text(json.dumps(history))
            with self.assertRaisesRegex(ValueError, "epoch 1"):
                uq_calibration.ensemble_hash(models, "ft_model.pk", verify_training=True)
            (models[1] / "ft_model.pk").write_bytes((models[0] / "ft_model.pk").read_bytes())
            with self.assertRaisesRegex(ValueError, "duplicate"):
                uq_calibration.ensemble_hash(models, "ft_model.pk")
            (source / "train.extxyz").write_text("new round")
            with self.assertRaisesRegex(ValueError, "stale"):
                uq_calibration.ensemble_hash(models, "ft_model.pk", verify_training=True)

    def test_threshold_and_target_are_fixed_in_al_yaml(self):
        v = uq_calibration.al_vars(CAMP / "config" / "al.yaml")
        self.assertEqual((v["AL_MIN_UNC"], v["AL_TARGET_FORCE_ERR"]), ("0.02", "0.02"))
        self.assertEqual(uq_calibration.target_from(CAMP / "config" / "al.yaml"), 0.02)
        self.assertEqual(uq_calibration.FIXED_MIN_UNC, 0.02)

    def test_check_only_blocks_never_changes_the_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            store = uq_calibration.Store(out)
            self.assertEqual(store.gate("abc", out)[0], 3)  # not checked yet: retry
            good = uq_calibration.missed([0.03, 0.01, 0.05], [0.03, 0.01, 0.04], target=0.02)
            rec = store.save("abc", [{"logdir": "m0", "checkpoint_sha256": "00"}], 0.02, {"fixed_threshold_check": good})
            self.assertEqual(rec["min_unc_eV_per_A"], 0.02)
            self.assertEqual(store.gate("abc", out)[0], 0)
            bad = uq_calibration.missed([0.005, 0.01, 0.05], [0.03, 0.04, 0.04], target=0.02)
            self.assertTrue(bad["fails"])
            rec = store.add_check("abc", bad)
            self.assertEqual(rec["min_unc_eV_per_A"], 0.02)
            rc, msg = store.gate("abc", out)
            self.assertEqual(rc, 5)  # failed: halt, owner decides
            self.assertIn("2 of 3 frames", msg)
            self.assertIn("stays 0.02", msg)
            self.assertEqual(policy.state_for(rc, mode="plan", optional=False), "blocked_decision")
            self.assertIn("blocked_decision", policy.HALT_STATES)
            self.assertFalse((out / "agents" / "uq-calibration" / "ensemble-uq.env").exists())

    def test_signed_override_allows_exactly_one_cycle(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            store = uq_calibration.Store(out)
            bad = uq_calibration.missed([0.005, 0.01, 0.05], [0.03, 0.04, 0.04], target=0.02)
            store.save("abc", [], 0.02, {"fixed_threshold_check": bad})
            ap = out / "agents" / "approvals"
            ap.mkdir(parents=True)
            (ap / "uq-abc.yaml").write_text(f"scope: uq-abc\napproved_by: owner\napproved_on: {dt.date.today()}\n"
                                            f"expires: {dt.date.today() + dt.timedelta(days=1)}\naccount: lrn130\nmax_node_hours: 1\n")
            rc, msg = store.gate("abc", out)
            self.assertEqual(rc, 0)
            self.assertIn("one cycle allowed by owner", msg)
            self.assertTrue((ap / "uq-abc.used.yaml").exists())
            rec = store.load("abc")
            self.assertTrue(rec["failed"])
            self.assertEqual(rec["min_unc_eV_per_A"], 0.02)
            self.assertEqual(len(rec["overrides"]), 1)
            self.assertEqual(store.gate("abc", out)[0], 5)  # the override is used up

    def test_engine_calibration_when_importable(self):
        try:
            import numpy as np
            from matsim_agents.workflows.active_learning.uncertainty import calibrate_uncertainty  # noqa: F401
        except ImportError:
            self.skipTest("matsim_agents not importable")
        rng = np.random.default_rng(0)
        err = rng.uniform(0.0, 0.06, 200)
        rep = uq_calibration.calibrate(np.maximum(0, err * 1.2 + rng.normal(0, 0.001, 200)), err, target=0.02, partition="validation")
        self.assertGreater(rep["spearman_score_vs_error"], 0.9)
        self.assertFalse(rep["fixed_threshold_check"]["fails"])
        rep = uq_calibration.calibrate(err * 0.3, err, target=0.02, partition="validation")
        self.assertTrue(rep["fixed_threshold_check"]["fails"])  # under-confident ensemble: cycle refused
        with self.assertRaises(ValueError):
            uq_calibration.calibrate(err, err, target=0.02, partition="test")


class ALAgentTest(unittest.TestCase):
    FAIL = {"fails": True, "n_above_target": 50}

    def _agent(self, out):
        from campaign_agents import al_agent
        return al_agent.ALAgent(CAMP, out)

    def test_cycle_selection_uses_fallback_inside_allowed_grid(self):
        with tempfile.TemporaryDirectory() as d:
            choice = self._agent(Path(d)).select_cycle(graph.load(CAMP / "campaign.yaml").data, use_llm=False)
            self.assertEqual((choice["tier_sites"], choice["temperature_K"]), (54, 1000))
            self.assertIn([54, 1000], choice["allowed"])
            self.assertIn([128, 1000], choice["allowed"])
            self.assertTrue(all(tier <= 128 for tier, _ in choice["allowed"]))
            self.assertTrue((Path(d) / "agents" / "al-agent" / "cycle-selection.json").is_file())

    def test_grow_until_the_check_passes(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            agent = self._agent(out)
            self.assertEqual(agent.current(), {"n_select": 100, "max_dft": 200})
            r = agent.decide({**self.FAIL, "missed_fraction": 0.30}, dft_used=200, ensemble="e1")
            self.assertEqual((r["decision"], r["next_max_dft"], r["next_n_select"]), ("grow", 400, 200))
            env = (out / "agents" / "al-agent" / "next-cycle.env").read_text()
            self.assertIn("AL_MAX_DFT=400", env)
            r = agent.decide({**self.FAIL, "missed_fraction": 0.20}, dft_used=400, ensemble="e2")
            self.assertEqual((r["decision"], r["next_max_dft"]), ("grow", 800))
            r = agent.decide({"fails": False, "missed_fraction": 0.05}, dft_used=800, ensemble="e3")
            self.assertEqual((r["decision"], r["next_max_dft"], r["next_n_select"]), ("continue", 200, 100))

    def test_stop_when_more_labels_stop_helping_and_gate_moves_on(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            agent = self._agent(out)
            agent.decide({**self.FAIL, "missed_fraction": 0.30}, dft_used=24, ensemble="e1")
            agent.decide({**self.FAIL, "missed_fraction": 0.29}, dft_used=48, ensemble="e2")
            r = agent.decide({**self.FAIL, "missed_fraction": 0.295}, dft_used=96, ensemble="e3")
            self.assertEqual(r["decision"], "stop")
            self.assertIn("stopped helping", r["reason"])
            self.assertIn("AL_DECISION=stop", (out / "agents" / "al-agent" / "next-cycle.env").read_text())
            rc, msg = uq_calibration.Store(out).gate("e3", out, agent=agent)
            self.assertEqual(rc, 6)
            with self.assertRaises(RuntimeError):
                agent.decide({**self.FAIL, "missed_fraction": 0.2}, dft_used=1, ensemble="e4")

    def test_stop_at_ceiling_and_total_cap(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            agent = self._agent(out)
            agent.cfg["stop"]["min_improvement"] = 0.0
            agent.cfg["stop"]["max_failed_cycles"] = 99
            decisions = []
            for i in range(8):
                decisions.append(agent.decide({**self.FAIL, "missed_fraction": 0.5 - 0.05 * i}, dft_used=10,
                                              ensemble=f"e{i}"))
                if decisions[-1]["decision"] == "stop":
                    break
            self.assertEqual([r["next_max_dft"] for r in decisions[:3]], [400, 800, 1000])
            self.assertTrue(all((r["next_max_dft"] or 0) <= 1000 for r in decisions))
            self.assertTrue(all(r["next_n_select"] >= 100 for r in decisions if r["next_n_select"] is not None))
            self.assertEqual(decisions[-1]["decision"], "stop")
            self.assertIn("ceiling", decisions[-1]["reason"])
        with tempfile.TemporaryDirectory() as d:
            agent = self._agent(Path(d))
            r = agent.decide({"fails": False, "missed_fraction": 0.0}, dft_used=10000, ensemble="e")
            self.assertEqual(r["decision"], "stop")

    def test_start_budget_below_the_100_frame_floor_is_refused(self):
        from campaign_agents import al_agent
        with tempfile.TemporaryDirectory() as d:
            camp = Path(d) / "camp"
            (camp / "config").mkdir(parents=True)
            text = (CAMP / "config" / "al-agent-lux.yaml").read_text().replace("n_select: 100", "n_select: 12")
            (camp / "config" / "al-agent-lux.yaml").write_text(text)
            with self.assertRaises(ValueError):
                al_agent.ALAgent(camp, Path(d) / "out")

    def test_gate_follows_a_grow_decision(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            agent = self._agent(out)
            store = uq_calibration.Store(out)
            bad = uq_calibration.missed([0.005, 0.01, 0.05], [0.03, 0.04, 0.04], target=0.02)
            store.save("abc", [], 0.02, {"fixed_threshold_check": bad})
            self.assertEqual(store.gate("abc", out, agent=agent)[0], 5)  # no agent decision yet
            agent.decide(bad, dft_used=200, ensemble="abc")
            rc, msg = store.gate("abc", out, agent=agent)
            self.assertEqual(rc, 0)
            self.assertIn("AL_MAX_DFT=400", msg)
            self.assertEqual(store.load("abc")["min_unc_eV_per_A"], 0.02)


class StageAgentsTest(unittest.TestCase):
    def test_every_campaign_stage_has_exactly_one_group(self):
        from campaign_agents import stage_agents
        groups, _ = stage_agents.load_groups(CAMP)
        self.assertEqual(set(groups), set(graph.load(CAMP / "campaign.yaml").stages))
        self.assertEqual(set(groups.values()),
                         {"setup", "radiation", "dft", "model", "physics", "kinetics", "classification"})

    def test_verdicts_from_log_patterns(self):
        from campaign_agents import stage_agents
        _, cfg = stage_agents.load_groups(CAMP)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            log = out / "pytest.log"
            log.write_text("37 passed, 1 warning\n")
            ok = stage_agents.review_stage(out, "offline_checks", cfg["specs"]["offline_checks"], cfg["suspicious"],
                                           exit_code=0, mode="plan", log=log)
            self.assertEqual(ok["verdict"], "ok")
            log.write_text("35 passed, 2 failed\n")
            bad = stage_agents.review_stage(out, "offline_checks", cfg["specs"]["offline_checks"], cfg["suspicious"],
                                            exit_code=0, mode="plan", log=log)
            self.assertEqual(bad["verdict"], "failed")
            log.write_text("RADIATION INPUTS: staged; spectrum NOT_VALIDATED\n")
            sus = stage_agents.review_stage(out, "radiation_inputs", cfg["specs"]["radiation_inputs"],
                                            cfg["suspicious"], exit_code=0, mode="plan", log=log)
            self.assertEqual(sus["verdict"], "suspicious")

    def test_group_and_reviewer_llms_assess_without_overriding_hard_gate(self):
        from campaign_agents import stage_agents
        replies = iter([
            {"assessment": "supported", "summary": "LLM opinion", "limitations": [],
             "recommended_next_stage": "inspect", "pillars": ["P3"]},
            {"assessment": "supported", "summary": "reviewed", "limitations": [],
             "recommended_next_stage": "inspect", "pillars": ["P3"]},
        ])
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            log = out / "stage.log"
            log.write_text("35 passed, 2 failed\n")
            with patch("campaign_agents.llm.propose_json", side_effect=lambda *a, **k: next(replies)) as call:
                result = stage_agents.run_group_and_review(
                    out, CAMP, 1, "offline_checks", exit_code=0, mode="execute", log=log,
                    campaign_data=graph.load(CAMP / "campaign.yaml").data, use_llm=True)
            self.assertEqual(call.call_count, 2)
            self.assertEqual(result["verdict"], "failed")
            self.assertEqual(result["scientific_assessments"]["hard_gate"], "failed")
            self.assertEqual(result["scientific_assessments"]["group"]["assessment"], "supported")
            self.assertEqual(stage_agents.Reviews(out).get("offline_checks")["scientific_assessments"],
                             result["scientific_assessments"])
            group = stage_agents.load_groups(CAMP)[0]["offline_checks"]
            for role in (group, "reviewer"):
                entries = stage_agents.AgentLog(out, role, []).entries(1)
                self.assertEqual(len(entries), 1)
                self.assertEqual(entries[0]["observations"]["scientific_assessment"]["assessment"], "supported")


class AgentLogTest(unittest.TestCase):
    def test_each_agent_logs_monitors_observations_and_decision_per_cycle(self):
        from campaign_agents import al_agent
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            agent = al_agent.ALAgent(CAMP, out)
            agent.decide({"fails": True, "n_above_target": 50, "missed_fraction": 0.3}, dft_used=200, ensemble="e1")
            agent.decide({"fails": False, "n_above_target": 50, "missed_fraction": 0.05}, dft_used=400, ensemble="e2")
            store = uq_calibration.Store(out)
            store.save("e2", [], 0.02, {"fixed_threshold_check": uq_calibration.missed([0.03], [0.03], target=0.02)})
            hp = hpo.HPO(CAMP, out, out / "data", out / "init")
            hp.next_batch(campaign_data=None, use_llm=False)
            logs = out / "agents" / "logs"
            self.assertEqual(sorted(p.name for p in logs.iterdir()), ["al", "hpo", "uq"])
            self.assertEqual(sorted(p.name for p in (logs / "al").iterdir() if p.is_dir()), ["cycle-001", "cycle-002"])
            self.assertTrue((logs / "al" / "chain.json").is_file())
            e = json.loads((logs / "al" / "cycle-001" / "log.jsonl").read_text().splitlines()[0])
            self.assertTrue(e["monitors"])
            self.assertEqual(e["observations"]["uq_check"]["missed_fraction"], 0.3)
            self.assertTrue(e["decision"]["outcome"].startswith("grow"))
            self.assertIn("check failed", e["decision"]["reason"])
            txt = (logs / "al" / "cycle-002" / "log.txt").read_text()
            for word in ("PROVENANCE", "MONITORS", "INPUTS", "OBSERVATIONS", "RULES APPLIED", "DECISION",
                         "outcome: continue", "reason: check passed", "ACTIONS"):
                self.assertIn(word, txt)
            self.assertTrue((logs / "hpo" / "cycle-001" / "log.txt").is_file())
            self.assertTrue((logs / "uq" / "cycle-001" / "log.jsonl").is_file())


class DecisionRecordTest(unittest.TestCase):
    def test_record_is_complete_and_traceable(self):
        from campaign_agents import agent_log
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            evidence = out / "evidence.log"
            evidence.write_text("37 passed\n")
            log = agent_log.AgentLog(out, "setup", ["stage log"], campaign_dir=CAMP)
            log.write(1, subject="offline_checks", observations={"exit_code": 0}, decision="ok", reason="37 passed",
                      rules=[{"rule": "exit code", "threshold": 0, "observed": 0, "passed": True}],
                      alternatives=["ok", "failed"], inputs=[evidence, out / "absent.json"],
                      actions=["verdict recorded"], pillars=["P3"])
            cdir = out / "agents" / "logs" / "setup" / "cycle-001"
            rec = json.loads((cdir / "log.jsonl").read_text().splitlines()[0])
            self.assertEqual(rec["schema"], "decision-record/1")
            for section in ("identity", "provenance", "monitors", "inputs", "observations", "rules", "decision",
                            "actions", "sha256"):
                self.assertIn(section, rec)
            prov = rec["provenance"]
            self.assertEqual(prov["campaign"], "w-alloy-lux")
            self.assertEqual(len(prov["engine_commit"]), 40)
            self.assertEqual(len(prov["pillars_sha256"]), 64)
            self.assertIn("agent-pillars.yaml", prov["config_sha256"])
            self.assertEqual(rec["inputs"][0]["sha256"], agent_log.sha256_file(evidence))
            self.assertEqual(rec["inputs"][1]["sha256"], "missing")
            self.assertEqual(rec["decision"]["alternatives"], ["ok", "failed"])
            rid = rec["identity"]["record_id"]
            self.assertTrue((cdir / "records" / f"{rid}.json").is_file())
            self.assertIn(agent_log.sha256_file(evidence), (cdir / "inputs.sha256").read_text())
            self.assertEqual(json.loads((cdir / "INDEX.json").read_text())[0]["record_id"], rid)

    def test_hash_chain_links_records_and_detects_tampering(self):
        from campaign_agents import agent_log
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            log = agent_log.AgentLog(out, "al", ["x"], campaign_dir=CAMP)
            for c in (1, 2, 3):
                log.write(c, observations={"c": c}, decision="continue", reason="check passed")
            ok, msg = agent_log.verify_chain(out, "al")
            self.assertTrue(ok, msg)
            r2 = json.loads((out / "agents/logs/al/cycle-002/log.jsonl").read_text())
            r1 = json.loads((out / "agents/logs/al/cycle-001/log.jsonl").read_text())
            self.assertEqual(r2["identity"]["previous_record"], r1["identity"]["record_id"])
            self.assertEqual(r2["identity"]["previous_record_sha256"], r1["sha256"])
            f = out / "agents/logs/al/cycle-002/log.jsonl"
            f.write_text(f.read_text().replace('"check passed"', '"check FAILED"'))
            ok, msg = agent_log.verify_chain(out, "al")
            self.assertFalse(ok)
            self.assertIn("does not match its sha256", msg)
            (out / "agents/logs/al/cycle-002/log.jsonl").unlink()
            ok, msg = agent_log.verify_chain(out, "al")
            self.assertFalse(ok)
            self.assertIn("missing or changed", msg)

    def test_every_agent_records_rules_and_alternatives(self):
        from campaign_agents import agent_log, al_agent
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            al_agent.ALAgent(CAMP, out).decide({"fails": True, "n_above_target": 50, "missed_fraction": 0.3},
                                                dft_used=200, ensemble="e1")
            store = uq_calibration.Store(out)
            store.save("e1", [], 0.02, {"fixed_threshold_check": uq_calibration.missed([0.03], [0.03], target=0.02)})
            hpo.HPO(CAMP, out, out / "data", out / "init").next_batch(campaign_data=None, use_llm=False)
            for agent in ("al", "uq", "hpo"):
                rec = json.loads(next((out / "agents" / "logs" / agent).glob("cycle-*/log.jsonl")).read_text()
                                 .splitlines()[0])
                self.assertTrue(rec["rules"], agent)
                self.assertTrue(rec["decision"]["alternatives"], agent)
                self.assertTrue(rec["decision"]["pillars"], agent)
                self.assertTrue(rec["inputs"], agent)
                self.assertTrue(agent_log.verify_chain(out, agent)[0], agent)


class RestartTest(unittest.TestCase):
    def test_torn_last_line_is_ignored_and_repaired_but_corruption_raises(self):
        from campaign_agents import jsonl
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.jsonl"
            f.write_text('{"a": 1}\n{"a": 2}\n{"a": ')
            self.assertEqual(jsonl.read_jsonl(f), [{"a": 1}, {"a": 2}])
            jsonl.append_jsonl(f, {"a": 3})
            self.assertEqual(jsonl.read_jsonl(f), [{"a": 1}, {"a": 2}, {"a": 3}])
            f.write_text('{"a": 1}\nnot json\n{"a": 2}\n')
            with self.assertRaisesRegex(ValueError, "corrupted"):
                jsonl.read_jsonl(f)

    def test_ledger_and_trials_survive_an_interrupted_append(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            led = approvals.Ledger(out)
            led.consume("x", "j1", 2.0)
            with led.path.open("a") as fh:
                fh.write('{"scope": "x", "kind": "res')  # killed mid-write
            led.consume("x", "j2", 1.0)
            self.assertEqual([r["job"] for r in led.entries("x")], ["j1", "j2"])
            tr = search.Trials(out / "t.jsonl")
            tr.add({"trial": 0, "status": "submitted"})
            with tr.path.open("a") as fh:
                fh.write('{"trial": 0, "sta')
            self.assertEqual(tr.all(), [{"trial": 0, "status": "submitted"}])

    def test_state_recovers_a_stage_result_written_before_a_kill(self):
        from campaign_agents.state import State
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            st = State(out)
            st.record("a", state="done")
            res = out / "agents" / "stage-results"
            (res / "b.json").write_text(json.dumps({"stage": "b", "state": "planned", "updated": "9999-01-01"}))
            self.assertEqual(State(out).stage("b")["state"], "planned")
            self.assertEqual(json.loads((out / "agents" / "state.json").read_text())["stages"]["a"]["state"], "done")

    def test_one_coordinator_per_output_dir_and_stale_lock_taken_over(self):
        import os
        import socket
        from campaign_agents.state import Lock, LockError
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            with Lock(out):
                with self.assertRaises(LockError):
                    Lock(out).__enter__()
            lock = out / "agents" / "coordinator.lock"
            self.assertFalse(lock.exists())
            lock.write_text(json.dumps({"host": socket.gethostname(), "pid": 2 ** 22 + 12345}))
            with Lock(out):
                self.assertEqual(json.loads(lock.read_text())["pid"], os.getpid())
            lock.write_text(json.dumps({"host": "another-host", "pid": 1}))
            with self.assertRaises(LockError):
                Lock(out).__enter__()

    def test_stage_steps_resume_from_markers(self):
        import subprocess
        common = CAMP / "stages" / "_common.sh"
        script = (
            'step_done() { [[ -f "$1/.complete" ]]; }\n'
            + "".join(l + "\n" for l in common.read_text().split("# Restart helpers.")[1].splitlines()[1:])
            + 'D="$1"; if step_done "$D"; then echo REUSED; else step_restart "$D"; mkdir -p "$D"; '
              'echo x > "$D/f"; step_complete "$D"; echo BUILT; fi\n')
        with tempfile.TemporaryDirectory() as d:
            sh = Path(d) / "s.sh"
            sh.write_text(script)
            target = Path(d) / "data"
            target.mkdir()
            (target / "half").write_text("")  # an interrupted build: no .complete
            r = subprocess.run(["bash", str(sh), str(target)], capture_output=True, text=True)
            self.assertIn("BUILT", r.stdout)
            self.assertIn("interrupted run", r.stderr)
            self.assertTrue(list(Path(d).glob("data.partial-*")))
            r = subprocess.run(["bash", str(sh), str(target)], capture_output=True, text=True)
            self.assertIn("REUSED", r.stdout)


class EnvelopeTest(unittest.TestCase):
    def _envelope(self, out: Path, **caps):
        ap = out / "agents" / "approvals"
        ap.mkdir(parents=True, exist_ok=True)
        import yaml as _y
        (ap / "envelope.yaml").write_text(_y.safe_dump({
            "scope": "envelope", "approved_by": "owner", "approved_on": str(dt.date.today()),
            "expires": str(dt.date.today() + dt.timedelta(days=30)), "account": "lrn130",
            "max_node_hours": caps.pop("total", 100), "max_failed_fraction": caps.pop("failed", 0.2), "caps": caps}))

    def test_spends_inside_caps_and_refuses_at_each_cap(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self._envelope(out, total=100, per_day=30, per_job=20, per_scope={"finetune_hpo": 12})
            auth = approvals.Authority(out)
            self.assertEqual(auth.reserve("finetune_hpo", "j1", 8).scope, "envelope")
            with self.assertRaisesRegex(approvals.ApprovalError, "per_scope"):
                auth.reserve("finetune_hpo", "j2", 8)
            with self.assertRaisesRegex(approvals.ApprovalError, "per_job"):
                auth.reserve("scf_tuning", "j3", 25)
            auth.reserve("scf_tuning", "j4", 20)
            with self.assertRaisesRegex(approvals.ApprovalError, "per_day"):
                auth.reserve("scf_tuning", "j5", 5)
            self.assertEqual(auth.status()["used_or_reserved"], 28)

    def test_total_failures_expiry_and_outside_envelope(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self._envelope(out, total=10)
            auth = approvals.Authority(out)
            with self.assertRaisesRegex(approvals.ApprovalError, "envelope total"):
                auth.reserve("x", "j", 11)
            with self.assertRaisesRegex(approvals.ApprovalError, "outside the envelope"):
                auth.reserve("dft_1024_scf", "j", 1, outside_envelope=True)
            for i in range(5):
                auth.ledger.outcome("x", f"f{i}", ok=i == 0)
            with self.assertRaisesRegex(approvals.ApprovalError, "jobs failed"):
                auth.reserve("x", "j", 1)
            with self.assertRaises(approvals.ApprovalError):
                approvals.Authority(out, today=dt.date.today() + dt.timedelta(days=60)).reserve("y", "j", 1)

    def test_envelope_cannot_exceed_campaign_ceiling(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self._envelope(out, total=approvals.MAX_CAMPAIGN_NODE_HOURS + 1)
            with self.assertRaisesRegex(approvals.ApprovalError, "campaign ceiling 60000"):
                approvals.load(out, "envelope")

    def test_own_approval_wins_and_campaign_marks_the_dft_stages_outside(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self._envelope(out, total=100)
            (out / "agents" / "approvals" / "finetune_hpo.yaml").write_text(
                f"scope: finetune_hpo\napproved_by: pi\napproved_on: {dt.date.today()}\n"
                f"expires: {dt.date.today() + dt.timedelta(days=1)}\naccount: csc709\nmax_node_hours: 4\n")
            appr = approvals.Authority(out).reserve("finetune_hpo", "j", 4)
            self.assertEqual((appr.scope, appr.account), ("finetune_hpo", "csc709"))
            self.assertEqual(approvals.Authority(out).status()["used_or_reserved"], 4)

    def test_own_approval_outside_the_envelope_counts_against_its_total(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self._envelope(out, total=100, per_job=20)
            (out / "agents" / "approvals" / "dft_1024_scf.yaml").write_text(
                f"scope: dft_1024_scf\napproved_by: pi\napproved_on: {dt.date.today()}\n"
                f"expires: {dt.date.today() + dt.timedelta(days=1)}\naccount: lrn130\nmax_node_hours: 500\n")
            auth = approvals.Authority(out)
            auth.reserve("dft_1024_scf", "probe", 32, outside_envelope=True)
            self.assertEqual(auth.status()["used_or_reserved"], 32)
            with self.assertRaisesRegex(approvals.ApprovalError, "envelope total"):
                auth.reserve("dft_1024_scf", "scf", 80, outside_envelope=True)
            self.assertEqual(auth.ledger.used("dft_1024_scf"), 32)
        c = graph.load(CAMP / "campaign.yaml")
        self.assertTrue(c.stages["defect_migration"].outside_envelope)
        for sid, st in c.stages.items():
            if st.needs_approval and not st.outside_envelope:
                self.assertIsNotNone(st.node_hours, sid)


class PillarsTest(unittest.TestCase):
    def test_every_llm_call_gets_the_pillars_and_must_cite_them(self):
        from campaign_agents import llm
        text, digest = llm.pillars(CAMP)
        for pid in [f"P{i}" for i in range(1, 13)]:
            self.assertIn(f"{pid}:", text)
        self.assertIn("CAMPAIGN GOAL", text)
        self.assertEqual(len(digest), 64)
        seen = {}

        class Fake:
            def __init__(self, reply):
                self.reply = reply

            def invoke(self, msgs):
                seen["system"] = msgs[0][1]
                return type("R", (), {"content": self.reply})()

        orig = llm.chat_model
        try:
            llm.chat_model = lambda data, role: Fake('{"proposals": [], "pillars": ["P2"]}')
            data = graph.load(CAMP / "campaign.yaml").data
            out = llm.propose_json(data, "hpo", "task text", "{}")
            self.assertTrue(seen["system"].startswith("CAMPAIGN GOAL"))
            self.assertIn("TASK:\ntask text", seen["system"])
            self.assertEqual(out["_pillars_sha256"], digest)
            llm.chat_model = lambda data, role: Fake('{"proposals": []}')
            with self.assertRaisesRegex(ValueError, "cites no pillar"):
                llm.propose_json(data, "hpo", "t", "{}")
        finally:
            llm.chat_model = orig
        with tempfile.TemporaryDirectory() as d, self.assertRaisesRegex(RuntimeError, "pillars"):
            llm.pillars(Path(d))

    def test_scientific_pillars_go_to_all_or_to_the_listed_roles(self):
        import yaml as _y
        from campaign_agents import llm
        data = _y.safe_load((CAMP / "config" / "agent-pillars.yaml").read_text())
        self.assertEqual(sorted(data["science"], key=lambda k: int(k[1:])), [f"S{i}" for i in range(1, 15)])
        common = {"S1", "S2", "S3", "S4", "S5", "S6", "S12"}
        for role, extra in {"kinetics": {"S8", "S9", "S13"}, "physics": {"S7", "S9"}, "dft": {"S11"},
                            "radiation": {"S10"}, "hpo": {"S7"},
                            "active_learning": {"S14"}, "al_shard": {"S14"}, "dft": {"S11", "S14"},
                            "scf_tuning": {"S11", "S14"}}.items():
            text, _ = llm.pillars(CAMP, role)
            got = {k for k in data["science"] if f"{k}: " in text}
            self.assertEqual(got, common | extra, role)
        for role in ("active_learning", "al_shard", "hpo", "reviewer"):
            text, _ = llm.pillars(CAMP, role)
            self.assertIn("P12: ", text, role)
            self.assertIn("pyramid", text, role)
        text, _ = llm.pillars(CAMP, "active_learning")
        self.assertIn("not maximize label throughput", text)
        self.assertIn("1,024-atom", text)
        self.assertIn("do not assume linear scaling", text)

    def test_no_earlier_llm_reasoning_reaches_the_next_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            tr = search.Trials(Path(d) / "t.jsonl")
            tr.add({"trial": 0, "config": {"lr": 1e-4}, "status": "done", "reason": "LLM SAID TRY HIGHER LR",
                    "metrics": {"best_val_loss": 0.1, "error": "free text"}})
            table = search.trial_table(tr)
            self.assertEqual(table[0]["metrics"], {"best_val_loss": 0.1})
            self.assertNotIn("LLM SAID", json.dumps(table))


class PolicyTest(unittest.TestCase):
    def test_exit_codes(self):
        self.assertEqual(policy.state_for(0, mode="plan", optional=False), "planned")
        self.assertEqual(policy.state_for(3, mode="plan", optional=False), "blocked_upstream")
        self.assertEqual(policy.state_for(5, mode="plan", optional=True), "skipped")
        self.assertEqual(policy.state_for(75, mode="execute", optional=False), "awaiting_approval")
        self.assertEqual(policy.state_for(42, mode="plan", optional=False), "failed")


class DriverStatusTest(unittest.TestCase):
    def _branch(self, root, hid, stages):
        run = root / "hypotheses" / "cycle-001" / hid / "run"
        (run / "agents").mkdir(parents=True)
        (run.parent / "hypothesis.json").write_text(json.dumps({"hypothesis_id": hid, "composition": {}}))
        (run / "agents" / "state.json").write_text(json.dumps({"stages": {k: {"state": v} for k, v in stages.items()}}))

    def test_all_halted_branches_stop_the_driver(self):
        from campaign_agents import hypotheses
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._branch(root, "H00", {"finetune": "failed"})
            self._branch(root, "H01", {"finetune": "blocked_decision"})
            self.assertTrue(hypotheses.driver_status(root, 3).startswith("halted"))
            self._branch(root, "H02", {"finetune": "submitted"})
            self.assertTrue(hypotheses.driver_status(root, 3).startswith("running cycle=1"))


class Fix4Test(unittest.TestCase):
    def _envelope(self, out, total=100, per_job=None):
        (out / "agents" / "approvals").mkdir(parents=True, exist_ok=True)
        caps = f"caps:\n  per_job: {per_job}\n" if per_job else ""
        (out / "agents" / "approvals" / "envelope.yaml").write_text(
            f"scope: envelope\napproved_by: owner\napproved_on: {dt.date.today()}\n"
            f"expires: {dt.date.today() + dt.timedelta(days=2)}\naccount: lrn130\nmax_node_hours: {total}\n" + caps)

    def test_stale_lock_from_another_host_is_taken_over(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            lock = out / "agents" / "coordinator.lock"
            lock.parent.mkdir(parents=True)
            old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=5)).isoformat()
            lock.write_text(json.dumps({"host": "login1-elsewhere", "pid": 1, "since": old}))
            with state.Lock(out):
                self.assertEqual(json.loads(lock.read_text())["pid"], os.getpid())
            fresh = dt.datetime.now(dt.timezone.utc).isoformat()
            lock.write_text(json.dumps({"host": "login1-elsewhere", "pid": 1, "since": fresh}))
            with self.assertRaises(state.LockError):
                with state.Lock(out):
                    pass

    def test_exhausted_budget_pauses_the_stage_instead_of_halting(self):
        self.assertIn("waiting_budget", policy.RETRY_STATES)
        self.assertNotIn("waiting_budget", policy.HALT_STATES)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self._envelope(out, total=0.1)
            st = graph.load(CAMP / "campaign.yaml").stages["finetune"]
            execute, _, note = coordinator._execute_decision(st, out, False, "awaiting_approval")
            self.assertFalse(execute)
            self.assertTrue(note.startswith(coordinator.BUDGET_WAIT), note)

    def test_per_job_cap_applies_to_each_slurm_job_of_a_stage(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self._envelope(out, total=1000, per_job=384)
            with self.assertRaises(approvals.ApprovalError):
                approvals.Authority(out).reserve("active_learning", "one-job", 552)
            approvals.Authority(out).reserve("active_learning", "five-arrays", 552, jobs=5)
        self.assertEqual(graph.load(CAMP / "campaign.yaml").stages["active_learning"].raw["slurm_jobs"], 3)

    def test_driver_status_separates_running_jobs_from_an_idle_campaign(self):
        from campaign_agents import hypotheses
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = root / "hypotheses" / "cycle-001" / "H00" / "run"
            (run / "agents").mkdir(parents=True)
            (run.parent / "hypothesis.json").write_text(json.dumps({"hypothesis_id": "H00", "composition": {}}))
            sfile = run / "agents" / "state.json"
            for stage_state, word in (("submitted", "running"), ("waiting_budget", "waiting_budget"),
                                      ("blocked_upstream", "idle")):
                sfile.write_text(json.dumps({"stages": {"finetune": {"state": stage_state}}}))
                self.assertTrue(hypotheses.driver_status(root, 3).startswith(word), stage_state)

    def test_active_learning_is_done_only_with_collected_labels(self):
        spec = stage_agents.load_groups(CAMP)[1]["specs"]["active_learning"]
        self.assertEqual(spec["outputs"], ["al-labels/labelled.extxyz", "al-labels/manifest.json"])
        src = (Path(coordinator.__file__)).read_text()
        self.assertIn('"AL_FANOUT_MODE": "collect"', src)


class OpsTest(unittest.TestCase):
    def _branch(self, root, hid, stages=None):
        run = root / "hypotheses" / "cycle-001" / hid / "run"
        (run / "agents").mkdir(parents=True, exist_ok=True)
        (run.parent / "hypothesis.json").write_text(json.dumps({"hypothesis_id": hid, "composition": {}}))
        (run / "agents" / "state.json").write_text(json.dumps({"stages": {k: {"state": v} for k, v in (stages or {}).items()}}))
        return run

    def test_transient_slurm_end_is_resubmitted_then_fails(self):
        camp = graph.load(CAMP / "campaign.yaml")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            coordinator._record_job(out, "finetune", ["4650001"])
            self.assertTrue(coordinator._resubmittable(camp, out, "finetune", "ended in states ['NODE_FAIL']"))
            coordinator._record_job(out, "finetune", ["4650002"])
            self.assertTrue(coordinator._resubmittable(camp, out, "finetune", "ended in states ['PREEMPTED']"))
            coordinator._record_job(out, "finetune", ["4650003"])
            self.assertFalse(coordinator._resubmittable(camp, out, "finetune", "ended in states ['NODE_FAIL']"))
            self.assertFalse(coordinator._resubmittable(camp, out, "hpo", "ended in states ['FAILED']"))

    def test_admission_counts_jobs_over_every_branch(self):
        camp = graph.load(CAMP / "campaign.yaml")
        admission = camp.data["execution_policy"]["admission"]
        admission.pop("max_nodes", None)
        admission.pop("max_user_jobs", None)
        limit = admission["max_jobs"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "hypotheses").mkdir()
            runs = [self._branch(root, f"H0{i}") for i in range(2)]
            coordinator._record_job(runs[0], "a", [str(500000 + i) for i in range(limit - 1)])
            self.assertFalse(coordinator.admission_full(camp, runs[1])[0])
            coordinator._record_job(runs[1], "b", ["600000"])
            full, why = coordinator.admission_full(camp, runs[1])
            self.assertTrue(full, why)

    def test_admission_waits_for_the_user_submit_limit(self):
        camp = graph.load(CAMP / "campaign.yaml")
        admission = camp.data["execution_policy"]["admission"]
        admission.pop("max_nodes", None)
        admission["max_user_jobs"] = 3
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            busy = type("R", (), {"stdout": "1\n2\n3\n"})()
            with patch.object(coordinator.subprocess, "run", return_value=busy):
                full, why = coordinator.admission_full(camp, out)
            self.assertTrue(full)
            self.assertIn("3 jobs queued", why)
            self.assertIn("waiting_capacity", policy.RETRY_STATES)

    def test_cycle_shared_stage_links_the_source_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = self._branch(root, "H00", {"generate_inputs": "done"})
            dst = self._branch(root, "H05")
            (src / "generated-inputs").mkdir()
            new, note = coordinator._link_shared_stage(CAMP / "campaign.yaml", src, dst, "generate_inputs")
            self.assertEqual(new, "done", note)
            other = self._branch(root, "H06")
            self.assertEqual(coordinator._link_shared_stage(CAMP / "campaign.yaml", src, other, "offline_checks")[0],
                             "waiting_shared")
        shared = set(graph.load(CAMP / "campaign.yaml").data["execution_policy"]["cycle_shared_stages"])
        self.assertTrue({"finetune", "finetune_ensemble", "hpo", "mlip_qualification"}.isdisjoint(shared))

    def test_cycle_shared_stage_keeps_each_branch_logs_directory_private(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = self._branch(root, "H00", {"offline_checks": "done"})
            (src / "logs").mkdir()
            (src / "logs" / "pytest.log").write_text("37 passed\n")
            dst = self._branch(root, "H05")
            new, note = coordinator._link_shared_stage(CAMP / "campaign.yaml", src, dst, "offline_checks")
            self.assertEqual(new, "done", note)
            self.assertFalse((dst / "logs").is_symlink())
            self.assertTrue((dst / "logs" / "pytest.log").is_symlink())
            (dst / "logs" / "spectra-pka-run.json").write_text("{}")
            self.assertFalse((src / "logs" / "spectra-pka-run.json").exists())

    def test_history_gives_earlier_cycles_of_all_branches_and_only_own_rows_this_cycle(self):
        from campaign_agents import lessons
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            runs = {(c, b): root / "hypotheses" / f"cycle-{c:03d}" / b / "run" for c in (1, 2) for b in ("H00", "H01")}
            for run in runs.values():
                run.mkdir(parents=True)
                lessons.record(run, "hpo", "trial", outcome="done")
            rows = lessons.context(runs[(2, "H00")], "hpo")["lessons"]
            seen = {(r["cycle"], r["branch"]) for r in rows}
            self.assertEqual(seen, {(1, "H00"), (1, "H01"), (2, "H00")})

    def test_batched_sacct_serves_every_poll(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            coordinator._record_job(out, "x", ["111", "222"])
            reply = type("R", (), {"returncode": 0, "stdout": "111|COMPLETED|60|1\n222_0|COMPLETED|60|1\n", "stderr": ""})()
            with patch("campaign_agents.coordinator.subprocess.run", return_value=reply) as run, \
                    patch.object(coordinator, "_sacct_resources", return_value={"status": "unavailable"}):
                coordinator.prefetch_sacct(["111", "222"])
                self.assertEqual(coordinator._poll_jobs(out, "x")[0], "completed")
                self.assertEqual(run.call_count, 1)
            coordinator._SACCT_CACHE.clear()

    def test_dependency_on_prerequisite_jobs_in_flight(self):
        camp = graph.load(CAMP / "campaign.yaml")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            coordinator._record_job(out, "finetune", ["4650010"])
            self.assertEqual(coordinator._dependency_jobs(out, camp.stages["finetune_ensemble"]), ["4650010"])

    def test_llm_calls_retry_then_use_the_fallback_binding(self):
        from campaign_agents import llm
        calls = []

        class Model:
            def __init__(self, name):
                self.name = name

            def invoke(self, messages):
                calls.append(self.name)
                if self.name != "claude-haiku-amazon":
                    raise RuntimeError("429 rate limited")
                return type("R", (), {"content": '{"ok": 1}'})()

        data = {"llm": {"default": "claude-opus-amazon", "fallback": "claude-haiku-amazon", "roles": {}}}
        with patch.object(llm, "chat_model", lambda d, r, key=None: Model(d["llm"]["default"])), \
                patch.object(llm.time, "sleep", lambda s: None):
            reply = llm._invoke_bounded(data, "hpo", [], attempts=3)
        self.assertEqual(calls, ["claude-opus-amazon"] * 3 + ["claude-haiku-amazon"])
        self.assertEqual(reply.content, '{"ok": 1}')

    def test_status_view_is_written_each_tick(self):
        from campaign_agents import hypotheses
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = self._branch(root, "H00", {"finetune": "submitted"})
            coordinator._record_job(run, "finetune", ["4650020"])
            hypotheses.write_status(root, 1, {"cycle": 1})
            view = json.loads((root / "campaign-status.json").read_text())
            self.assertEqual(view["branches"]["H00"]["finetune"], "submitted")
            self.assertEqual(view["jobs_in_flight"][0]["job_ids"], ["4650020"])



class EnvGuardTest(unittest.TestCase):
    @staticmethod
    def _py(d, pkgs):
        p = Path(d) / "py.sh"
        p.write_text("#!/bin/sh\nprintf '%s\\n' " + " ".join(pkgs) + "\n")  # called as: py -m pip freeze
        p.chmod(0o755)
        return str(p)

    def test_drift_is_refused_until_upgraded_and_old_baselines_are_kept(self):
        from campaign_agents import env_guard
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "run"
            root.mkdir()
            rec = lambda pkgs: env_guard.record(root, d, d, "r", self._py(d, pkgs))
            self.assertEqual(rec(["a==1"]), 0)
            self.assertEqual(rec(["a==1"]), 0)
            self.assertEqual(rec(["a==2"]), 3)
            self.assertIn("a==2", (root / "logs" / "env-drift.diff").read_text())
            (root / "STOP").write_text("env drift now\n")
            row = env_guard.accept(root, self._py(d, ["a==2"]), "upgrade a", "tester")
            self.assertEqual((row["kind"], row["by"], row["stop_removed"]), ("env_upgrade", "tester", True))
            self.assertEqual(len(list(root.glob("pip-freeze.baseline.*.txt"))), 1)
            self.assertEqual(len(list((root / "logs").glob("env-drift.*.diff"))), 1)
            self.assertEqual(rec(["a==2"]), 0)
            st = env_guard.status(root, self._py(d, ["a==2"]))
            self.assertTrue(st["matches"])
            self.assertEqual([u["note"] for u in st["upgrades"]], ["upgrade a"])
            self.assertFalse(env_guard.accept(root, self._py(d, ["a==2"]), "again", "tester")["changed"])

    def test_a_first_start_baseline_is_migrated(self):
        from campaign_agents import env_guard
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "run"
            root.mkdir()
            (root / "pip-freeze.first.txt").write_text("a==1\n")
            self.assertEqual(env_guard.record(root, d, d, "r", self._py(d, ["a==1"])), 0)
            self.assertTrue((root / "pip-freeze.baseline.txt").is_file())



class LlmNetworkTest(unittest.TestCase):
    def test_llm_client_resolves_ipv4_only(self):
        import socket
        from campaign_agents import llm  # noqa: F401 - importing installs the IPv4 preference
        self.assertTrue(getattr(socket.getaddrinfo, "_ipv4_only", False))
        rows = socket.getaddrinfo("localhost", 443)
        self.assertTrue(rows)
        self.assertTrue(all(r[0] == socket.AF_INET for r in rows))



class ReviewLlmScopeTest(unittest.TestCase):
    def _review(self, mode, assess):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "stage.log"
            log.write_text("35 passed\n")
            with patch.object(stage_agents, "assess", side_effect=assess):
                return stage_agents.run_group_and_review(Path(d), CAMP, 1, "offline_checks", exit_code=0, mode=mode,
                                                        log=log, campaign_data={}, use_llm=True)

    def test_plan_runs_are_reviewed_without_the_llm(self):
        review = self._review("plan", AssertionError("LLM called for a plan run"))
        self.assertIsNone(review["scientific_assessments"]["reviewer"])

    def test_executed_stages_still_get_both_llm_assessments(self):
        calls = []
        reply = {"assessment": "supported", "summary": "", "limitations": [], "recommended_next_stage": "", "pillars": ["P1"]}
        review = self._review("execute", lambda *a, **k: calls.append(a[1]) or reply)
        self.assertEqual(len(calls), 2)
        self.assertEqual(review["scientific_assessments"]["reviewer"], reply)



class RefusedSubmissionTest(unittest.TestCase):
    def test_a_released_reservation_frees_the_envelope(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "agents" / "approvals").mkdir(parents=True)
            (out / "agents" / "approvals" / "envelope.yaml").write_text(
                f"scope: envelope\napproved_by: owner\napproved_on: {dt.date.today()}\n"
                f"expires: {dt.date.today() + dt.timedelta(days=2)}\naccount: lrn130\nmax_node_hours: 10\n"
                "caps:\n  per_day: 10\n")
            auth = approvals.Authority(out)
            auth.reserve("finetune", "res-1", 8)
            with self.assertRaises(approvals.ApprovalError):
                auth.reserve("finetune", "res-2", 8)
            auth.ledger.release("res-1", "sbatch refused")
            self.assertEqual(auth.ledger.used("envelope"), 0.0)
            auth.reserve("finetune", "res-2", 8)  # per_day and the total are free again

    def test_every_stage_sbatch_selects_gpus_and_hpc_builds_are_shared(self):
        import re
        for rel in ("stages/finetune.sh", "stages/finetune_ensemble.sh", "stages/defect_migration.sh"):
            text = (CAMP / rel).read_text()
            assert "--gpus-per-node" in text, rel
        for rel in ("hpo.py", "scf_tuning.py"):
            assert "--gpus-per-node" in (Path(coordinator.__file__).parent / rel).read_text(), rel
        for rel in ("radiation_inputs.sh", "demo_sector_transport.sh", "pka_spectra.sh"):
            text = (CAMP / "stages" / rel).read_text()
            assert not re.search(r"PROJECT_ROOT\}/\.hpc-build", text), rel
        assert "HPC_BUILD_ROOT" in (CAMP / "stages" / "_common.sh").read_text()
        self.assertEqual(graph.load(CAMP / "campaign.yaml").stages["dft_validation"].raw["mode"], "login")



class EvidenceTest(unittest.TestCase):
    def _campaign(self, d):
        root = Path(d)
        run = root / "hypotheses" / "cycle-001" / "H03" / "run"
        (run / "agents").mkdir(parents=True)
        return root, run

    def test_events_land_at_the_campaign_root_with_cycle_and_branch(self):
        from campaign_agents import events
        with tempfile.TemporaryDirectory() as d:
            root, run = self._campaign(d)
            st = state.State(run)
            st.record("finetune", state="submitted", note="x")
            st.record("finetune", state="submitted", note="same state: no event")
            st.record("finetune", state="done")
            rows = [json.loads(x) for x in (root / "agents" / "events.jsonl").read_text().splitlines()]
            self.assertEqual([(r["kind"], r["state"], r["cycle"], r["branch"]) for r in rows],
                             [("stage_state", "submitted", 1, "H03"), ("stage_state", "done", 1, "H03")])

    def test_error_signatures_collapse_ids_paths_and_numbers(self):
        from campaign_agents import events
        a = events.signature("ok\nsbatch: error: Batch job 470901 submission failed for /lustre/a/b.sh (rc 1)\n")
        b = events.signature("sbatch: error: Batch job 470955 submission failed for /lustre/x/y.sh (rc 2)")
        self.assertEqual(a, b)
        self.assertIsNone(events.signature("all fine\n35 passed\n"))

    def test_job_record_compares_reserved_with_used(self):
        from campaign_agents import events
        with tempfile.TemporaryDirectory() as d:
            root, run = self._campaign(d)
            out = type("R", (), {"returncode": 0, "stderr": "",
                                 "stdout": "4650001|COMPLETED|2026-12-09T10:00:00|2026-12-09T11:00:00|"
                                           "2026-12-09T13:00:00|7200|1|04:00:00\n"})()
            with patch("campaign_agents.events.subprocess.run", return_value=out):
                rec = events.job_record(run, "finetune", ["4650001"], reserved=4.0, declared=4.0, end_state="completed")
            self.assertEqual((rec["node_hours_used"], rec["queue_wait_h"], rec["run_h"]), (2.0, 1.0, 2.0))
            self.assertTrue((root / "agents" / "job-records.jsonl").is_file())

    def test_digest_is_bounded_and_aggregates_the_evidence(self):
        from campaign_agents import events
        with tempfile.TemporaryDirectory() as d:
            root, run = self._campaign(d)
            state.State(run).record("finetune", state="failed")
            for i in range(400):
                events.emit(run, "submission_refused", stage="finetune", signature="sbatch: missing GPU selection",
                            log=f"/x/{i}.log")
                events.emit(run, "decision", stage="finetune", reason="x" * 200)
            events.append_jsonl(root / "agents" / "job-records.jsonl",
                                {"stage": "finetune", "node_hours_used": 3.0, "node_hours_declared": 4.0,
                                 "queue_wait_h": 0.5, "end_state": "completed"})
            dg = events.build_digest(root)
            self.assertLessEqual(len(json.dumps(dg, default=str).encode()), events.DIGEST_MAX_BYTES)
            self.assertEqual(dg["errors"][0]["count"], 400)
            self.assertEqual(dg["errors"][0]["branches"], ["H03"])
            self.assertEqual(dg["stage_cost"]["finetune"]["used_median"], 3.0)
            self.assertEqual(dg["branches"]["cycle-001/H03"]["states"], {"failed": 1})
            self.assertTrue(dg["inputs_sha256"]["events"])

    def test_digest_failure_rates_honor_ledger_reset(self):
        from campaign_agents import events
        with tempfile.TemporaryDirectory() as d:
            root, _ = self._campaign(d)
            records = root / "agents" / "job-records.jsonl"
            now = dt.datetime.now(dt.timezone.utc)
            before = (now - dt.timedelta(hours=3)).isoformat()
            reset = (now - dt.timedelta(hours=2)).isoformat()
            after = (now - dt.timedelta(hours=1)).isoformat()
            events.append_jsonl(records, {"at": before, "stage": "active_learning",
                                          "node_hours_used": 1.0, "queue_wait_h": 0.0,
                                          "end_state": "failed", "resubmits": 0})
            events.append_jsonl(root / "agents" / "ledger.jsonl",
                                {"at": reset, "kind": "failure_window_reset"})
            events.append_jsonl(records, {"at": after, "stage": "active_learning",
                                          "node_hours_used": 2.0, "queue_wait_h": 0.0,
                                          "end_state": "completed", "resubmits": 0})
            digest = events.build_digest(root)
            self.assertEqual(digest["slurm"]["jobs_recorded"], 1)
            self.assertEqual(digest["slurm"]["failed"], 0)
            self.assertEqual(digest["slurm"]["lifetime_jobs_recorded"], 2)
            self.assertEqual(digest["slurm"]["lifetime_failed"], 1)
            self.assertEqual(digest["stage_cost"]["active_learning"]["jobs"], 1)
            self.assertEqual(digest["stage_cost"]["active_learning"]["failed"], 0)

    def test_digest_includes_shard_failure_logs_for_repairs(self):
        from campaign_agents import events
        with tempfile.TemporaryDirectory() as d:
            root, run = self._campaign(d)
            fanout = run / "active-learning-fanout"
            fanout.mkdir()
            log = fanout / "worker.log"
            log.write_text("NameError: run is not defined\n")
            at = dt.datetime.now(dt.timezone.utc).isoformat()
            (fanout / "shard-failures.tsv").write_text(
                f"{at}\t{log}\tNameError: run is not defined\n"
            )
            digest = events.build_digest(root)
            error = next(e for e in digest["errors"] if e["signature"] == events.signature("NameError: run is not defined"))
            self.assertEqual(error["count"], 1)
            self.assertEqual(error["stages"], ["active_learning:shard"])
            self.assertEqual(error["branches"], ["H03"])
            self.assertEqual(error["example_log"], str(log))

    def test_evidence_never_breaks_the_campaign(self):
        from campaign_agents import events
        events.emit(Path("/proc/nonexistent/run"), "x")  # unwritable: silently skipped



class SubmissionContractTest(unittest.TestCase):
    def test_every_stage_sbatch_carries_the_flags_lux_requires(self):
        import re
        repo = Path(coordinator.__file__).resolve().parents[2]
        files = sorted((CAMP / "stages").glob("*.sh")) + [repo / "tools" / "campaign_agents" / n
                                                          for n in ("hpo.py", "scf_tuning.py")]
        seen = 0
        for f in files:
            lines = f.read_text().splitlines()
            for i, line in enumerate(lines):
                if re.search(r'(sbatch|submit_with_backoff)(["\']?,)? +(["\']?)--parsable', line) and not line.lstrip().startswith("#"):
                    block = " ".join(lines[i:i + 5])
                    seen += 1
                    for flag in ("-A", "-p", "--gpus", "-t"):
                        self.assertRegex(block, rf'(^|[\s"\'(]){re.escape(flag)}', f"{f.name}:{i + 1} lacks {flag}")
        self.assertGreaterEqual(seen, 6)

    def test_launcher_does_not_reserve_what_the_coordinator_reserved(self):
        text = (Path(coordinator.__file__).resolve().parents[2] / "tools" / "hpc" / "campaign_launch.sh").read_text()
        line = next(x for x in text.splitlines() if "stage_hours" in x and "if [" in x)
        self.assertIn('BUDGET_RESERVED:-0}" != 1', line)

    def test_job_ids_printed_as_a_python_list_are_found(self):
        self.assertEqual(coordinator._submitted_job_ids("submitted: ['470999', '471000']"), ["470999", "471000"])

    def test_a_stage_without_a_slurm_job_releases_its_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "agents" / "approvals").mkdir(parents=True)
            (out / "agents" / "approvals" / "envelope.yaml").write_text(
                f"scope: envelope\napproved_by: owner\napproved_on: {dt.date.today()}\n"
                f"expires: {dt.date.today() + dt.timedelta(days=2)}\naccount: lrn130\nmax_node_hours: 100\n")
            (out / "agents" / "state.json").write_text(json.dumps({"stages": {"finetune": {"state": "awaiting_approval"}}}))

            def run_stage(campaign_yaml, sid, *, output_dir, execute, env_extra, log_dir):
                log_dir.mkdir(parents=True, exist_ok=True)
                log = log_dir / f"{sid}.log"
                log.write_text("prepared inputs; nothing submitted\n")
                return 0, log

            with patch("campaign_agents.coordinator.launch.run_stage", side_effect=run_stage), \
                    patch("campaign_agents.coordinator.stage_agents.report"):
                coordinator.tick(CAMP / "campaign.yaml", out, use_llm=False)
            led = approvals.Ledger(out)
            self.assertEqual(led.used("envelope"), 0.0)
            self.assertTrue(any(r["kind"] == "released" and "without a Slurm job" in r.get("reason", "")
                                for r in led._rows()))



class AgentHistoryTest(unittest.TestCase):
    @staticmethod
    def _run(root, cycle, branch):
        run = Path(root) / "hypotheses" / f"cycle-{cycle:03d}" / branch / "run"
        (run / "agents").mkdir(parents=True, exist_ok=True)
        return run

    def test_lessons_from_cycle_1_reach_cycle_2_and_sibling_branches(self):
        from campaign_agents import lessons
        with tempfile.TemporaryDirectory() as d:
            c1 = self._run(d, 1, "H00")
            lessons.record(c1, "hpo", "trial", outcome="diverged", config={"lr": 1e-4}, best_epoch=1)
            lessons.record(c1, "hpo", "trial", outcome="done", config={"lr": 3e-5}, score=0.4)
            lessons.record(self._run(d, 1, "H03"), "hpo", "trial", outcome="done", config={"lr": 1e-5}, score=0.5)
            ctx = lessons.context(self._run(d, 2, "H00"), "hpo")
            self.assertEqual(ctx["current"], {"cycle": 2, "branch": "H00"})
            self.assertEqual(ctx["lessons_total"], 3)
            self.assertEqual({(r["cycle"], r["branch"]) for r in ctx["lessons"]}, {(1, "H00"), (1, "H03")})
            self.assertEqual(ctx["aggregate"]["outcomes"]["trial"], {"diverged": 1, "done": 2})
            self.assertTrue(ctx["sha256"])

    def test_history_is_bounded_and_keeps_aggregates_of_trimmed_rows(self):
        from campaign_agents import lessons
        with tempfile.TemporaryDirectory() as d:
            run = self._run(d, 1, "H00")
            for i in range(500):
                lessons.record(run, "al_shard", "split", outcome="continue", shard=f"T{i % 20:02d}",
                               labels_per_tier={"54": 40, "1024": 8}, observations={"uncertainty": i / 500})
            ctx = lessons.context(run, "al_shard")
            self.assertLessEqual(len(json.dumps(ctx, default=str).encode()), lessons.MAX_BYTES + 100)
            self.assertLessEqual(len(ctx["lessons"]), lessons.MAX_ROWS)
            self.assertEqual(ctx["aggregate"]["outcomes"]["split"], {"continue": 500})

    def test_earlier_cycles_trials_are_given_to_the_search_but_not_this_cycles(self):
        from campaign_agents import lessons
        with tempfile.TemporaryDirectory() as d:
            for cycle, status in ((1, "diverged"), (2, "done")):
                p = self._run(d, cycle, "H00") / "finetune-hpo" / "trials.jsonl"
                p.parent.mkdir(parents=True)
                p.write_text(json.dumps({"trial": 0, "config": {"lr": cycle}, "status": status,
                                         "metrics": {"score": 0.3, "note": "text dropped"}}) + "\n")
            earlier = lessons.earlier_trials(self._run(d, 2, "H00"), "finetune-hpo/trials.jsonl")
            self.assertEqual([(r["cycle"], r["status"]) for r in earlier], [(1, "diverged")])
            self.assertEqual(earlier[0]["metrics"], {"score": 0.3})

    def test_every_llm_request_carries_the_role_history(self):
        from campaign_agents import lessons, llm
        with tempfile.TemporaryDirectory() as d:
            run = self._run(d, 2, "H01")
            lessons.record(self._run(d, 1, "H00"), "hpo", "winner", outcome="confirmed", score=0.2)
            seen = {}

            def invoke(data, role, messages, **_kw):
                seen["user"] = messages[1][1]
                return type("R", (), {"content": '{"ok": 1, "pillars": ["P1"]}'})()

            with patch.dict(os.environ, {"OUTPUT_DIR": str(run)}), \
                    patch.object(llm, "pillars", lambda *a: ("BASE", "sha")), \
                    patch.object(llm, "_invoke_bounded", side_effect=invoke):
                out = llm.propose_json({"_campaign_dir": d}, "hpo", "task", "{}")
            history = json.loads(seen["user"].split("HISTORY:\n", 1)[1])
            self.assertEqual(history["lessons"][0]["kind"], "winner")
            self.assertEqual(out["_history_sha256"], history["sha256"])
            with patch.dict(os.environ, {"OUTPUT_DIR": str(run), "MATSIM_LLM_NO_HISTORY": "1"}), \
                    patch.object(llm, "pillars", lambda *a: ("BASE", "sha")), \
                    patch.object(llm, "_invoke_bounded", side_effect=invoke):
                out = llm.propose_json({"_campaign_dir": d}, "hpo", "task", "{}")
            self.assertNotIn("HISTORY:", seen["user"])


class JobStateFixTest(unittest.TestCase):
    """Ended jobs stop counting against admission; AL pilot timeouts are not failures."""

    def test_pilot_stops_claiming_before_the_checkpoint_margin(self):
        import subprocess
        script = (CAMP / "stages" / "active_learning_fanout.sh").read_text()
        function = "pilot_has_time() {" + script.split("pilot_has_time() {", 1)[1].split("\n}", 1)[0] + "\n}"
        for deadline, minimum, now, expected in [(2000, 1200, 800, 0), (2000, 1200, 801, 1),
                                                  (2000, 1200, 2100, 1), ("", 1200, 800, 0)]:
            result = subprocess.run(["bash", "-c", function + '\npilot_has_time "$1" "$2" "$3"',
                                     "test", str(deadline), str(minimum), str(now)])
            self.assertEqual(result.returncode, expected)

    def test_ended_stage_jobs_are_no_longer_counted(self):
        camp = graph.load(CAMP / "campaign.yaml")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "hypotheses").mkdir()
            run = root / "hypotheses" / "cycle-001" / "H00" / "run"
            run.mkdir(parents=True)
            coordinator._record_job(run, "active_learning", [str(700000 + i) for i in range(camp.data["execution_policy"]["admission"]["max_jobs"])])
            self.assertTrue(coordinator.admission_full(camp, run)[0])
            coordinator._mark_jobs_ended(run, "active_learning", "completed")
            self.assertFalse(coordinator.admission_full(camp, run)[0])

    def test_pilot_timeout_with_shards_left_is_not_a_failure(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            fan = out / "active-learning-fanout"
            (fan / "claims").mkdir(parents=True)
            (fan / "fanout-plan.json").write_text(json.dumps({"shards": [{"tiers": [{}, {}]}, {"tiers": [{}, {}]}]}))
            (fan / "claims" / "t54-0" / "done").parent.mkdir()
            (fan / "claims" / "t54-0" / "done").touch()
            why = "Slurm job 472286 ended in states ['TIMEOUT']"
            self.assertTrue(coordinator._pilots_timed_out_with_work_left(out, "active_learning", why))
            self.assertTrue(coordinator._pilots_timed_out_with_work_left(
                out, "active_learning", "Slurm jobs ['490188', '490189'] ended in states "
                "['CANCELLED BY 14767', 'CANCELLED BY 14767']"))
            self.assertTrue(coordinator._pilots_timed_out_with_work_left(
                out, "active_learning", "Slurm jobs ['1'] completed"))
            self.assertFalse(coordinator._pilots_timed_out_with_work_left(out, "finetune", why))
            self.assertFalse(coordinator._pilots_timed_out_with_work_left(out, "active_learning", "Slurm job 1 ended in states ['FAILED']"))
            for shard in range(1, 4):
                (fan / "claims" / f"t54-{shard}").mkdir()
                (fan / "claims" / f"t54-{shard}" / "done").touch()
            self.assertFalse(coordinator._pilots_timed_out_with_work_left(out, "active_learning", why))


if __name__ == "__main__":
    unittest.main()


class BudgetAccountingFixTest(unittest.TestCase):
    def test_stage_reservation_ids_are_unique_for_concurrent_branches(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            self._envelope(out)
            stage = graph.load(CAMP / "campaign.yaml").stages["active_learning"]
            first = coordinator._execute_decision(stage, out, False, "planned")
            second = coordinator._execute_decision(stage, out, False, "planned")
            self.assertTrue(first[0])
            self.assertTrue(second[0])
            self.assertNotEqual(first[1]["BUDGET_RESERVATION_ID"], second[1]["BUDGET_RESERVATION_ID"])

    def test_partial_submission_tracks_jobs_and_keeps_the_reservation(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            self._envelope(out)
            state.State(out).record("finetune", state="awaiting_approval")

            def submit(campaign_yaml, sid, *, output_dir, execute, env_extra, log_dir):
                log_dir.mkdir(parents=True, exist_ok=True)
                log = log_dir / f"{sid}.log"
                log.write_text("submitted tier 54: job 123456 (4 pilots)\n"
                               "sbatch: error: AssocMaxSubmitJobLimit\n")
                return 1, log

            with patch("campaign_agents.coordinator.launch.run_stage", side_effect=submit), \
                    patch("campaign_agents.coordinator.stage_agents.report"):
                coordinator.tick(CAMP / "campaign.yaml", out, use_llm=False)
            self.assertEqual(state.State(out).stage("finetune")["state"], "submitted")
            jobs = json.loads((out / "agents/jobs.json").read_text())["finetune"]
            self.assertEqual(jobs["job_ids"], ["123456"])
            self.assertGreater(approvals.Ledger(out).used("envelope"), 0)

    def test_settled_usage_replaces_reservation_in_daily_and_scope_caps(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            self._envelope(out, "caps:\n  per_day: 10\n  per_scope: {active_learning: 10}\n")
            authority = approvals.Authority(out)
            authority.reserve("active_learning", "first", 8)
            authority.ledger.consume("envelope", "first", 2)
            authority.reserve("active_learning", "second", 8)
            with self.assertRaises(approvals.ApprovalError):
                authority.reserve("active_learning", "third", 1)
            authority.ledger.release("second", "submission refused")
            authority.reserve("active_learning", "replacement", 8)

    def _envelope(self, out, extra=""):
        (out / "agents" / "approvals").mkdir(parents=True, exist_ok=True)
        (out / "agents" / "approvals" / "envelope.yaml").write_text(
            f"scope: envelope\napproved_by: owner\napproved_on: {dt.date.today()}\n"
            f"expires: {dt.date.today() + dt.timedelta(days=2)}\naccount: lrn130\nmax_node_hours: 100\n" + extra)

    def test_ledger_key_does_not_overwrite_the_slurm_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self._envelope(out, "reservation: walloy-res\n")
            appr = approvals.Authority(out).reserve("finetune", "stage-finetune-1", 4)
            self.assertEqual((appr.reservation, appr.ledger_job), ("walloy-res", "stage-finetune-1"))

    def test_array_job_usage_sums_every_task(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self._envelope(out)
            auth = approvals.Authority(out)
            auth.reserve("active_learning", "al-1", 10)
            with patch("campaign_agents.approvals.subprocess.run") as run:
                run.return_value = type("R", (), {"stdout": "3600|1\n3600|1\n7200|1\n", "returncode": 0})()
                self.assertEqual(auth.reconcile_job("active_learning", "al-1", sacct_job=["123456"]), 4.0)

    def test_failed_stage_job_is_charged_and_counted_as_a_failure(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self._envelope(out)
            approvals.Authority(out).reserve("finetune", "res-1", 4)
            coordinator._record_job(out, "finetune", ["4650001"], reservation_id="res-1")
            (out / "agents" / "state.json").write_text(json.dumps({"stages": {"finetune": {"state": "submitted"}}}))
            def sacct(cmd, **kw):  # coordinator and approvals patch the same subprocess.run
                out_ = "FAILED|1800|1\n" if "--format=State,ElapsedRaw,AllocNodes" in cmd else "1800|1\n"
                return type("R", (), {"stdout": out_, "returncode": 0, "stderr": ""})()

            with patch("campaign_agents.coordinator.subprocess.run", side_effect=sacct), \
                    patch("campaign_agents.coordinator.stage_agents.report"):
                rows = dict((r[0], r[1]) for r in coordinator.tick(CAMP / "campaign.yaml", out, use_llm=False))
            self.assertEqual(rows["finetune"], "failed")
            auth = approvals.Authority(out)
            rows = auth.ledger._rows()
            self.assertEqual(auth.ledger.used("envelope"), 0.5)
            self.assertEqual([r["ok"] for r in rows if r["kind"] == "outcome"], [False])

    def test_job_ids_are_found_in_every_stage_submit_message(self):
        text = "submitted job 4650001\nsubmitted tier 2: job 4650002 (4 nodes per task)\nSubmitted batch job 4650003\n"
        self.assertEqual(coordinator._submitted_job_ids(text), ["4650001", "4650002", "4650003"])

    def test_concurrent_reservations_never_exceed_the_envelope(self):
        import multiprocessing as mp
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self._envelope(out)
            ctx = mp.get_context("fork")
            procs = [ctx.Process(target=_try_reserve, args=(out, i)) for i in range(12)]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
            self.assertLessEqual(approvals.Authority(out).ledger.used("envelope"), 100.0)


def _try_reserve(out, i):
    try:
        approvals.Authority(out).reserve("active_learning", f"job-{i}", 10)
    except approvals.ApprovalError:
        pass


class ScaleInstrumentationTest(unittest.TestCase):
    def test_shard_role_splits_over_both_models_stably(self):
        from campaign_agents import llm
        data = {"llm": {"default": "claude-opus-amazon", "roles": {"al_shard": ["muse-spark", "claude-haiku-amazon"]}}}
        picks = [llm.binding_name(data, "al_shard", f"T{t:02d}-A{a:03d}") for t in range(20) for a in range(50)]
        self.assertEqual(set(picks), {"muse-spark", "claude-haiku-amazon"})
        self.assertLess(abs(picks.count("muse-spark") - 500), 80)
        self.assertEqual(llm.binding_name(data, "al_shard", "T03-A007"), llm.binding_name(data, "al_shard", "T03-A007"))
        self.assertEqual(llm.binding_name(data, "hpo", "x"), "claude-opus-amazon")

    def test_gpu_log_gives_compute_vram_and_memory_activity_per_gpu(self):
        from campaign_agents import performance
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "gpu.log"
            log.write_text("sample=2026-12-09T00:00:00Z\nGPU[0]          : GPU use (%): 90\n"
                           "GPU[0]          : GPU Memory Allocated (VRAM%): 40\n"
                           "GPU[0]          : GPU Memory Read/Write Activity (%): 20\n"
                           "sample=2026-12-09T00:00:01Z\nGPU[0]          : GPU use (%): 70\n"
                           "GPU[0]          : GPU Memory Allocated (VRAM%): 60\n"
                           "1: GPU[3]          : GPU use (%): 10\n")
            g = performance._gpu_samples(log)
        self.assertEqual((g["status"], g["samples"], g["gpus_seen"]), ("measured", 2, 2))
        self.assertEqual(g["per_gpu"]["0:0"]["use_percent"], {"mean": 80.0, "max": 90.0})
        self.assertEqual(g["vram_percent"], {"mean": 50.0, "max": 60.0})
        self.assertEqual(g["memory_activity_percent"]["max"], 20.0)
        self.assertIn("1:3", g["per_gpu"])

    def test_job_resources_from_sacct_and_gpus_from_the_submit_line(self):
        rows = ("471183|203|14:27.757|128||billing=128,cpu=128,mem=3079936M,node=1|1\n"
                "471183.batch|203|00:17.495|128|212872K|cpu=128,mem=3079936M,node=1|1\n"
                "471183.0|91|03:51.723|8|3744724K|cpu=8,mem=128G,node=1|1\n")
        replies = [type("R", (), {"stdout": rows, "returncode": 0})(),
                   type("R", (), {"stdout": "sbatch -N 1 --gpus-per-node=8 -t 04:00:00 job.sh\n", "returncode": 0})()]
        with patch("campaign_agents.coordinator.subprocess.run", side_effect=replies):
            r = coordinator._sacct_resources("471183")
        self.assertEqual((r["wall_seconds"], r["cpus"], r["gpus"]), (203, 128, 8))
        self.assertAlmostEqual(r["cpu_seconds"], 867.8, places=1)
        self.assertAlmostEqual(r["cpu_efficiency"], 867.757 / (203 * 128), places=3)
        self.assertAlmostEqual(r["max_rss_gib"], 3744724 * 1024 / 2 ** 30, places=3)

    def test_performance_report_rolls_up_agents_by_role_and_model(self):
        from campaign_agents import events, performance
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "hypotheses").mkdir()
            for i, (model, s, att) in enumerate([("muse-spark", 2.0, 1), ("claude-haiku-amazon", 4.0, 2),
                                                 ("muse-spark", 6.0, 1)]):
                events.emit(root, "llm_call", role="al_shard", model=model, agent=f"T00-A{i % 2:03d}", ok=True,
                            seconds=s, attempts=att, queue_s=0.5, input_tokens=100, output_tokens=10)
            r = performance.report(root)
            self.assertEqual((r["agents_total"], r["llm_calls_total"]), (2, 3))
            self.assertEqual(r["by_role"]["al_shard"]["retries"], 1)
            self.assertEqual(r["by_model"]["muse-spark"]["calls"], 2)
            self.assertEqual(r["by_model"]["muse-spark"]["median_call_s"], 6.0)
            self.assertTrue((root / "performance-report.json").is_file())
            agents = json.loads((root / "agents/performance/agents.json").read_text())["agents"]
            self.assertEqual({a["agent"] for a in agents}, {"T00-A000", "T00-A001"})


class PerModelSlotTest(unittest.TestCase):
    def test_each_model_has_its_own_concurrency_cap(self):
        import threading
        from campaign_agents import llm
        data = {"execution_policy": {"admission": {"max_llm_calls": 1, "max_llm_calls_per_model": {"a": 2, "b": 3}}}}
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"CAMPAIGN_ROOT": d}):
            held, peak, lock, go = {"a": 0, "b": 0}, {"a": 0, "b": 0}, threading.Lock(), threading.Event()

            def call(model):
                with llm._llm_slot(data, model):
                    with lock:
                        held[model] += 1
                        peak[model] = max(peak[model], held[model])
                    go.wait(0.3)
                    with lock:
                        held[model] -= 1

            ts = [threading.Thread(target=call, args=(m,)) for m in "aaaaabbbbb"]
            [t.start() for t in ts]
            [t.join() for t in ts]
            self.assertEqual(peak, {"a": 2, "b": 3})
            self.assertTrue((Path(d) / "agents/llm-slots-a").is_dir() and (Path(d) / "agents/llm-slots-b").is_dir())


class StrandedReservationTest(unittest.TestCase):
    def test_runtime_remediation_preserves_completed_claims(self):
        from campaign_agents import supervisor
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = root / "hypotheses/cycle-001/H00/run"
            claims = run / "active-learning-fanout/claims"
            done = claims / "t54-0"
            unfinished = claims / "t54-1"
            done.mkdir(parents=True)
            unfinished.mkdir()
            (done / "done").touch()
            log = run / "active-learning-fanout/temperatures/T00/agents/A001/tier-54/logs/worker-x.log"
            log.parent.mkdir(parents=True)
            log.write_text("ModuleNotFoundError: No module named 'torch_scatter'\n")
            (run / "agents").mkdir()
            (run / "agents/state.json").write_text(json.dumps(
                {"stages": {"active_learning": {"state": "failed"}}}))
            (run / "agents/jobs.json").write_text(json.dumps(
                {"active_learning": {"job_ids": ["101"], "status": "failed"}}))
            with patch("campaign_agents.supervisor._runtime_ready", return_value=(True, "")), \
                 patch("campaign_agents.supervisor.subprocess.run"), \
                 patch("campaign_agents.supervisor._reset") as reset:
                result = supervisor.remediate_runtime_failures(root, Path(d), "/engine")
            self.assertEqual(result[0]["failure"], "torch_scatter_missing")
            self.assertTrue((done / "done").is_file())
            self.assertFalse(unfinished.exists())
            self.assertTrue(any((run / "active-learning-fanout").glob("runtime-reset-*/t54-1")))
            reset.assert_called_once_with(
                run, "active_learning", "verified runtime recovery: torch_scatter_missing",
                preserve_al_claims=True,
            )

    def test_pending_jobs_of_an_ended_reservation_go_to_the_normal_queue(self):
        calls = []

        def fake(cmd, **_kw):
            calls.append(cmd)
            if cmd[0] == "squeue":
                return type("R", (), {"stdout": "101|ces-old\n102|(null)\n103|ces-live\n", "returncode": 0})()
            if cmd[:3] == ["scontrol", "show", "res"]:
                return type("R", (), {"stdout": "ReservationName=ces-live StartTime=x\n", "returncode": 0})()
            return type("R", (), {"stdout": "", "returncode": 0})()

        with patch("campaign_agents.coordinator.subprocess.run", side_effect=fake):
            moved = coordinator.release_stranded_reservations(["101", "102", "103"])
        self.assertEqual(moved, ["101"])
        self.assertIn(["scontrol", "update", "JobId=101", "Reservation="], calls)
        self.assertEqual(coordinator.release_stranded_reservations([]), [])

    def test_pending_jobs_from_an_old_engine_pin_are_cancelled_and_replanned(self):
        from campaign_agents import supervisor
        calls = []

        def fake(cmd, **_kw):
            calls.append(cmd)
            stdout = "201|/x/matsim-agents-pin-2bc16085\n202|/x/matsim-agents-pin-eca452c2\n203|/x/other\n"
            return type("R", (), {"stdout": stdout if cmd[0] == "squeue" else "", "returncode": 0})()

        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "hypotheses" / "cycle-001" / "H00" / "run"
            (run / "agents").mkdir(parents=True)
            (run / "agents" / "jobs.json").write_text(json.dumps(
                {"active_learning": {"job_ids": ["201", "202", "203"], "status": "submitted"}}))
            with patch("campaign_agents.supervisor.subprocess.run", side_effect=fake), \
                 patch("campaign_agents.supervisor._reset") as reset, \
                 patch("campaign_agents.supervisor.os.path.realpath", side_effect=lambda p: p):
                done = supervisor.requeue_stale_pin(Path(d), {}, "/x/matsim-agents-pin-eca452c2")
            self.assertEqual(done, [{"branch": "H00", "stage": "active_learning", "requeued": ["201"]}])
            self.assertIn(["scancel", "201"], calls)
            reset.assert_called_once()
