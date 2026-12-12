"""tools/hpc/telemetry.sh: gate, no-op-on-failure, event/heartbeat shape, ordering, labels, verify (fake `module`, fake Omnistat wrapper; no compute)."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
HELPER = REAL / "tools" / "hpc" / "telemetry.sh"

FAKE_SITE_CONFIG = """[omnistat.collectors]
port = 8001
[omnistat.collectors.rms]
job_detection_file = /tmp/omni_rmsjobinfo
[omnistat.usermode]
victoria_binary = /nonexistent/victoria-metrics-prod
victoria_datadir = /lustre/orion/%(SLURM_JOB_ACCOUNT)s/scratch/%(USER)s/omnistat/%(SLURM_JOB_ID)s
"""

FAKE_WRAPPER = """#!/bin/bash
echo "wrapper $*" >> "${FAKE_LOG}"
[ "${FAKE_USERMODE_FAIL:-0}" = 1 ] && [[ " $* " == *" --start "* ]] && exit 7
[ -z "${FAKE_EXPORTERS:-}" ] || [[ " $* " != *" --start "* ]] || echo "${FAKE_EXPORTERS} exporters available (verification took 0.00s)"
exit 0
"""
FAKE_CURL = """#!/bin/bash
value() { echo '{"status":"success","data":{"resultType":"vector","result":[{"metric":{},"value":[1700000000,"'"$1"'"]}]}}'; }
case "$*" in
  *health*) exit 0 ;;
  *ai4s_stage_info*) value "${FAKE_LABEL_NODES:-1}" ;;
  *count*rocm_utilization*) value "${FAKE_GPU_NODES:-1}" ;;
  *) value 37.5 ;;
esac
"""


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.cbin = self.tmp / "cbin"   # fake curl: on the caller's PATH (the heartbeat runs in the caller's shell, not in Omnistat's)
        self.cbin.mkdir()
        for d, name, body in ((self.bin, "omnistat-wrapper", FAKE_WRAPPER), (self.cbin, "curl", FAKE_CURL)):
            f = d / name
            f.write_text(body)
            f.chmod(0o755)
        self.site_cfg = self.tmp / "site-omnistat.config"
        self.site_cfg.write_text(FAKE_SITE_CONFIG)
        self.log = self.tmp / "fake.log"
        self.log.write_text("")
        self.root = self.tmp / "run" / "telemetry"
        self.jobdir = self.root / "4242"

    def env(self, **extra: str) -> dict[str, str]:
        e = {k: v for k, v in os.environ.items()
             if not k.startswith(("AI4S_", "SLURM_", "OMNISTAT", "BASH_FUNC_", "BASH_ENV", "KCONV_"))}
        e["PATH"] = f"{self.cbin}:{e['PATH']}"
        e.update(SLURM_JOB_ID="4242", SLURM_JOB_NODELIST="", FAKE_LOG=str(self.log), AI4S_TELEMETRY_ROOT=str(self.root),
                 AI4S_TELEMETRY_HEARTBEAT_S="0", AI4S_TELEMETRY_TIMEOUT_CMD="", FAKE_BIN=str(self.bin), FAKE_SITE_CFG=str(self.site_cfg))
        e.update(extra)
        return e

    def sh(self, body: str, module: str = "good", **extra: str) -> subprocess.CompletedProcess:
        # `module` is a shell function, as under Lmod: it changes the CURRENT shell, so the helper must keep it in a subshell.
        fn = {
            "good": 'module() { echo "module $*" >> "$FAKE_LOG"; case "$1" in load) export OMNISTAT_CONFIG="$FAKE_SITE_CFG" OMNISTAT_WRAPPER="$FAKE_BIN/omnistat-wrapper"; export PATH="$FAKE_BIN:$PATH"; export LEAKED=1;; esac; }',
            "silent": 'module() { echo "module $*" >> "$FAKE_LOG"; }',   # a module name that loads nothing
            "absent": "unset -f module",
        }[module]
        script = f'{fn}\nsource "{HELPER}"\nPATH0="$PATH"\n{body}'
        return subprocess.run(["bash", "-c", script], env=self.env(**extra), capture_output=True, text=True, cwd=self.tmp)

    def events(self, name: str = "events.jsonl") -> list[dict]:
        p = self.jobdir / name
        return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines()


class Gate(_Base):
    def test_off_values_are_total_noops(self) -> None:
        for val in ({}, {"AI4S_TELEMETRY": "none"}, {"AI4S_TELEMETRY": "bogus"}):
            with self.subTest(val=val):
                r = self.sh('ai4s_telemetry_start st; ai4s_telemetry_mark a start; ai4s_telemetry_heartbeat; ai4s_telemetry_stop; echo "rc=$? P=$PATH=$PATH0"', **val)
                self.assertIn("rc=0", r.stdout)
                self.assertFalse(self.root.exists(), "telemetry off must write nothing")
                self.assertEqual(self.calls(), [], "no module / omnistat call when off")

    def test_defaults_record(self) -> None:
        r = self.sh("ai4s_telemetry_defaults")
        rec = dict(line.split("\t") for line in r.stdout.splitlines())
        self.assertNotIn("python_module", rec)
        self.assertEqual(rec["omnistat_module"], "omnistat-wrapper/1.16.0")
        self.assertEqual(rec["port"], "9090")


class OmnistatPath(_Base):
    def test_start_stop_order_events_and_environment_isolation(self) -> None:
        r = self.sh('ai4s_telemetry_start dft_128atom_test; echo "rc=$?"; echo "PATHSAME=$([ "$PATH" = "$PATH0" ] && echo y || echo n) LEAKED=${LEAKED:-unset}";'
                    'ai4s_telemetry_mark mesh4 start n=1; ai4s_telemetry_mark mesh4 end rc=134; ai4s_telemetry_stop; ai4s_telemetry_stop',
                    AI4S_TELEMETRY="omnistat")
        self.assertIn("rc=0", r.stdout)
        self.assertIn("PATHSAME=y LEAKED=unset", r.stdout, "Omnistat's environment must stay in a subshell")
        calls = self.calls()
        # only the site wrapper module is loaded; the wrapper loads Omnistat's python and ROCm in its own process
        self.assertIn("module load omnistat-wrapper/1.16.0", calls)
        cfg = self.jobdir / "omnistat.config"
        self.assertEqual([c for c in calls if c.startswith("wrapper")],
                         [f"wrapper usermode --configfile {cfg} --start --interval 10 --pushinterval 1.0000",
                          f"wrapper usermode --configfile {cfg} --stopexporters",
                          f"wrapper usermode --configfile {cfg} --stopserver"])
        ev = self.events()
        self.assertEqual([e["event"] for e in ev], ["start", "verify", "mark", "mark", "end"])
        start = ev[0]
        self.assertEqual((start["slurm_jobid"], start["stage_id"], start["source"], start["interval_s"], start["port"]), ("4242", "dft_128atom_test", "omnistat", 10, 9090))
        self.assertTrue(start["hosts"] and start["ts"].endswith("Z"))
        self.assertEqual((ev[2]["step"], ev[2]["phase"], ev[2]["n"]), ("mesh4", "start", "1"))
        self.assertEqual(ev[3]["rc"], "134")
        # the rendered config redirects data and the rms detection file; the site config is untouched
        text = cfg.read_text()
        self.assertIn(f"victoria_datadir = {self.jobdir}/omnistat-db", text)
        self.assertIn(f"job_detection_file = {self.jobdir}/rms_jobinfo", text)
        self.assertEqual(self.site_cfg.read_text(), FAKE_SITE_CONFIG)
        self.assertTrue((self.jobdir / "omnistat-db").is_dir())

    def test_interval_override_and_invalid_fallback(self) -> None:
        self.sh("ai4s_telemetry_start s; ai4s_telemetry_stop", AI4S_TELEMETRY="omnistat", AI4S_TELEMETRY_INTERVAL="1")
        self.assertIn(f"wrapper usermode --configfile {self.jobdir}/omnistat.config --start --interval 1 --pushinterval 1.0000", self.calls())
        self.log.write_text("")
        self.sh("ai4s_telemetry_start s; ai4s_telemetry_stop", AI4S_TELEMETRY="omnistat", AI4S_TELEMETRY_INTERVAL="fast")
        self.assertTrue(any(c.endswith("--start --interval 10 --pushinterval 1.0000") for c in self.calls()))

    def test_stage_id_env_beats_argument_and_start_is_once_per_job(self) -> None:
        self.sh("ai4s_telemetry_start fallback; ai4s_telemetry_start again; ai4s_telemetry_stop", AI4S_TELEMETRY="omnistat", AI4S_STAGE_ID="from_env")
        starts = [e for e in self.events() if e["event"] == "start"]
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]["stage_id"], "from_env")

    def test_exit_trap_stops_and_keeps_the_exit_status(self) -> None:
        r = self.sh("ai4s_telemetry_start s; exit 3", AI4S_TELEMETRY="omnistat")
        self.assertEqual(r.returncode, 3)
        self.assertEqual([e["event"] for e in self.events()], ["start", "verify", "end"])
        self.assertTrue(any("--stopserver" in c for c in self.calls()))

    def test_existing_exit_trap_is_not_replaced(self) -> None:
        r = self.sh("trap 'echo mine' EXIT; ai4s_telemetry_start s; exit 0", AI4S_TELEMETRY="omnistat")
        self.assertIn("mine", r.stdout)
        self.assertEqual([e["event"] for e in self.events()], ["start", "verify"], "no stop without the caller calling it")

    def test_heartbeat_shape_and_background_loop_leaves_nothing(self) -> None:
        r = self.sh('ai4s_telemetry_start s; sleep 2.6; kill -0 "$AI4S_TELEMETRY_HB_PID" && echo alive; PID=$AI4S_TELEMETRY_HB_PID; ai4s_telemetry_stop;'
                    ' sleep 0.3; kill -0 "$PID" 2>/dev/null && echo STILL || echo gone',
                    AI4S_TELEMETRY="omnistat", AI4S_TELEMETRY_HEARTBEAT_S="1")
        self.assertIn("alive", r.stdout)
        self.assertIn("gone", r.stdout)
        hb = self.events("heartbeat.jsonl")
        self.assertGreaterEqual(len(hb), 3)   # the immediate one plus at least two periodic ones
        first = hb[0]
        self.assertEqual((first["event"], first["slurm_jobid"], first["stage_id"], first["source"], first["omnistat"], first["gpu_util_mean"]),
                         ("heartbeat", "4242", "s", "omnistat", "up", 37.5))
        self.assertEqual(hb[-1]["state"], "running")


class LabelsAndVerify(_Base):
    def test_config_gets_the_external_collector_and_labels_follow_the_open_steps(self) -> None:
        r = self.sh('ai4s_telemetry_start "dft 128"; cat "$AI4S_TELEMETRY_JOB_DIR/labels.prom"; echo --;'
                    'ai4s_telemetry_mark mesh4 start; ai4s_telemetry_mark "relax b" start; cat "$AI4S_TELEMETRY_JOB_DIR/labels.prom"; echo --;'
                    'ai4s_telemetry_mark mesh4 end rc=0; cat "$AI4S_TELEMETRY_JOB_DIR/labels.prom"; ai4s_telemetry_stop', AI4S_TELEMETRY="omnistat")
        first, both, last = r.stdout.split("--\n")
        self.assertEqual(first, 'ai4s_stage_info{stage="dft_128"} 1\n')
        self.assertEqual(both.splitlines()[1:], ['ai4s_step_info{stage="dft_128",step="mesh4"} 1', 'ai4s_step_info{stage="dft_128",step="relax_b"} 1'])
        self.assertEqual(last.splitlines(), ['ai4s_stage_info{stage="dft_128"} 1', 'ai4s_step_info{stage="dft_128",step="mesh4"} 0', 'ai4s_step_info{stage="dft_128",step="relax_b"} 1'])
        text = (self.jobdir / "omnistat.config").read_text()
        self.assertIn("[omnistat.collectors]\nenable_external = True\n", text)
        self.assertIn(f'[omnistat.collectors.external]\nscript = /bin/cat "{self.jobdir}/labels.prom"\ntimeout_secs = 5\n', text)
        self.assertEqual(self.site_cfg.read_text(), FAKE_SITE_CONFIG)

    def test_labels_off_leaves_the_config_and_the_job_dir_alone(self) -> None:
        self.sh("ai4s_telemetry_start s; ai4s_telemetry_mark a start; ai4s_telemetry_stop", AI4S_TELEMETRY="omnistat", AI4S_TELEMETRY_LABELS="off")
        self.assertNotIn("external", (self.jobdir / "omnistat.config").read_text())
        self.assertFalse((self.jobdir / "labels.prom").exists())
        self.assertFalse((self.jobdir / "steps.open").exists())
        verify = next(e for e in self.events() if e["event"] == "verify")
        self.assertEqual((verify["ok"], verify["label_nodes"]), (True, None))

    def test_a_site_that_runs_its_own_external_script_keeps_it(self) -> None:
        self.site_cfg.write_text(FAKE_SITE_CONFIG.replace("port = 8001\n", "port = 8001\nenable_external = True\n") + "[omnistat.collectors.external]\nscript = /site/script\n")
        self.sh("ai4s_telemetry_start s; ai4s_telemetry_stop", AI4S_TELEMETRY="omnistat")
        text = (self.jobdir / "omnistat.config").read_text()
        self.assertEqual((text.count("enable_external"), text.count("[omnistat.collectors.external]")), (1, 1))
        self.assertIn("script = /site/script", text)

    def test_verify_is_written_once_by_the_first_heartbeat_that_sees_every_node(self) -> None:
        r = self.sh("ai4s_telemetry_start s; ai4s_telemetry_heartbeat; ai4s_telemetry_heartbeat; ai4s_telemetry_stop",
                    AI4S_TELEMETRY="omnistat", FAKE_GPU_NODES="3", FAKE_LABEL_NODES="3")
        self.assertEqual(r.returncode, 0, r.stderr)
        verify = [e for e in self.events() if e["event"] == "verify"]
        self.assertEqual(len(verify), 1)
        self.assertEqual((verify[0]["ok"], verify[0]["gpu_nodes"], verify[0]["label_nodes"], verify[0]["expected"]), (True, 3, 3, 1))
        self.assertEqual([e["event"] for e in self.events()], ["start", "verify", "end"])

    def test_missing_labels_are_reported_at_stop_and_never_fail_the_job(self) -> None:
        r = self.sh("set -euo pipefail\nai4s_telemetry_start s\nai4s_telemetry_heartbeat\nai4s_telemetry_stop\necho finished", AI4S_TELEMETRY="omnistat", FAKE_LABEL_NODES="0")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("finished", r.stdout)
        verify = [e for e in self.events() if e["event"] == "verify"]
        self.assertEqual([(v["ok"], v["gpu_nodes"], v["label_nodes"]) for v in verify], [(False, 1, 0)])


class NeverFails(_Base):
    def run_all(self, module: str, **extra: str) -> subprocess.CompletedProcess:
        return self.sh("set -euo pipefail\nai4s_telemetry_start st\necho started\nai4s_telemetry_mark m start\nai4s_telemetry_heartbeat\nai4s_telemetry_stop\necho finished",
                       module=module, AI4S_TELEMETRY="omnistat", **extra)

    def check_soft_failure(self, r: subprocess.CompletedProcess, reason_part: str) -> None:
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("finished", r.stdout)
        ev = self.events()
        self.assertEqual(ev[0]["event"], "start")
        self.assertEqual(ev[0]["source"], "none")
        self.assertIn(reason_part, ev[0]["reason"])
        self.assertEqual([e["event"] for e in ev], ["start", "mark", "end"], "events are still recorded, labelled source none")
        self.assertEqual(self.events("heartbeat.jsonl")[0]["omnistat"], "skipped")

    def test_module_that_loads_nothing(self) -> None:
        r = self.run_all("silent")
        self.check_soft_failure(r, "OMNISTAT_CONFIG")
        self.assertFalse(any(c.startswith("wrapper") for c in self.calls()))

    def test_no_module_command(self) -> None:
        self.check_soft_failure(self.run_all("absent"), "module command unavailable")

    def test_usermode_start_failure(self) -> None:
        r = self.run_all("good", FAKE_USERMODE_FAIL="1")
        self.check_soft_failure(r, "--start failed")
        self.assertFalse(any("--stopserver" in c for c in self.calls()), "no stop for a collector that never started")

    def test_start_with_no_exporter_is_a_soft_failure_and_stops_the_server(self) -> None:
        r = self.run_all("good", FAKE_EXPORTERS="0 of 2")
        self.check_soft_failure(r, "0/2 exporters available")
        self.assertEqual(sum("--stopserver" in c for c in self.calls()), 1)
        self.assertFalse(any("--stopexporters" in c for c in self.calls()))

    def test_partial_start_is_recorded_and_collection_goes_on(self) -> None:
        self.run_all("good", FAKE_EXPORTERS="1 of 2")
        start = next(e for e in self.events() if e["event"] == "start")
        self.assertEqual((start["source"], start["exporters"], start["exporters_launched"]), ("omnistat", 1, 2))

    def test_unwritable_root_is_silent(self) -> None:
        f = self.tmp / "afile"
        f.write_text("x")
        r = self.sh("set -euo pipefail\nai4s_telemetry_start s\nai4s_telemetry_mark a start\nai4s_telemetry_stop\necho ok",
                    AI4S_TELEMETRY="omnistat", AI4S_TELEMETRY_ROOT=str(f / "sub"))
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "ok"))


if __name__ == "__main__":
    unittest.main()
