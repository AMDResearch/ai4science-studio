"""qe_kconv_job.sbatch + telemetry: the srun argv is identical with telemetry off / none / omnistat; events, markers and the exit status (fake srun, module, omnistat wrapper)."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
LUX = REAL / "campaigns" / "w-alloy-lux" / "deployments-lux"
JOB = LUX / "campaigns" / "qe-1024" / "qe_kconv_job.sbatch"

FAKE_SRUN = """#!/bin/bash
echo "ARGS: $*"
echo "!    total energy              =     -1.0 Ry"
echo "     convergence has been achieved in   3 iterations"
echo "   JOB DONE."
exit 134
"""
FAKE_WRAPPER = '#!/bin/bash\necho "wrapper $*" >> "${FAKE_LOG}"\nexit 0\n'


class KconvJob(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.bin, self.mbin = self.tmp / "bin", self.tmp / "modbin"
        self.bin.mkdir(), self.mbin.mkdir()
        for d, name, body in ((self.bin, "srun", FAKE_SRUN), (self.bin, "pw.x", "#!/bin/bash\nexit 0\n"), (self.mbin, "omnistat-wrapper", FAKE_WRAPPER)):
            f = d / name
            f.write_text(body)
            f.chmod(0o755)
        self.cfg = self.tmp / "site.config"
        self.cfg.write_text("[omnistat.usermode]\nvictoria_datadir = /x\n[omnistat.collectors.rms]\njob_detection_file = /tmp/x\n")
        self.log = self.tmp / "fake.log"
        self.log.write_text("")

    def run_job(self, name: str, **extra: str) -> tuple[subprocess.CompletedProcess, Path]:
        kdir = self.tmp / name
        (kdir / "k4").mkdir(parents=True)
        (kdir / "k4" / "pw.in").write_text("&system\n/\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("AI4S_", "SLURM_", "OMP_", "SRUN_", "RANKS_PER", "NPOOL", "UCX_", "OMPI_MCA", "BASH_FUNC_", "BASH_ENV", "OMNISTAT"))}
        env.update(PATH=f"{self.bin}:{env['PATH']}", PW_BIN=str(self.bin / "pw.x"), PROJECT_ROOT=str(self.tmp), LUX_DIR=str(LUX), KCONV_DIR=str(kdir),
                   MESHES="4", SLURM_JOB_ID="777", SLURM_JOB_NUM_NODES="1", FAKE_LOG=str(self.log), FAKE_MBIN=str(self.mbin), FAKE_CFG=str(self.cfg),
                   AI4S_TELEMETRY_HEARTBEAT_S="0", AI4S_TELEMETRY_TIMEOUT_CMD="")
        env.update(extra)
        # Lmod-style `module` function, exported to the job script
        prelude = 'module() { case "$1" in load) export OMNISTAT_CONFIG="$FAKE_CFG" OMNISTAT_WRAPPER="$FAKE_MBIN/omnistat-wrapper";; esac; }; export -f module; '
        r = subprocess.run(["bash", "-c", prelude + f'bash "{JOB}"'], env=env, capture_output=True, text=True, cwd=self.tmp)
        return r, kdir

    @staticmethod
    def argv(kdir: Path) -> str:
        return next(line for line in (kdir / "k4" / "pw.out").read_text().splitlines() if line.startswith("ARGS:"))

    def test_srun_argv_and_results_identical_off_none_and_omnistat(self) -> None:
        r0, k0 = self.run_job("off")
        r1, k1 = self.run_job("none", AI4S_TELEMETRY="none")
        r2, k2 = self.run_job("omni", AI4S_TELEMETRY="omnistat", AI4S_TELEMETRY_INTERVAL="1")
        for r in (r0, r1, r2):
            self.assertEqual(r.returncode, 0, r.stderr)
        # paths differ per run dir only in the pw.in location, which is relative: the argv must be byte-identical
        self.assertEqual(self.argv(k0), self.argv(k1))
        self.assertEqual(self.argv(k0), self.argv(k2))
        self.assertIn("--ntasks-per-node=8 -c 16 --mem=0 --cpu-bind=cores --mpi=pmix", self.argv(k2))
        for k in (k0, k1, k2):
            self.assertEqual((k / "k4" / "pw.out").read_text().splitlines()[1:], (k0 / "k4" / "pw.out").read_text().splitlines()[1:])
        self.assertFalse((k0 / "telemetry").exists())
        self.assertFalse((k1 / "telemetry").exists())
        self.assertEqual([c for c in self.log.read_text().splitlines() if c.startswith("wrapper")][0:1],
                         [f"wrapper usermode --configfile {k2}/telemetry/777/omnistat.config --start --interval 1 --pushinterval 1.0000"])

    def test_events_markers_and_order_with_omnistat(self) -> None:
        r, k = self.run_job("omni", AI4S_TELEMETRY="omnistat", AI4S_STAGE_ID="dft_128atom_test")
        self.assertEqual(r.returncode, 0, r.stderr)
        ev = [json.loads(line) for line in (k / "telemetry" / "777" / "events.jsonl").read_text().splitlines()]
        self.assertEqual([(e["event"], e.get("phase")) for e in ev], [("start", None), ("mark", "start"), ("mark", "end"), ("verify", None), ("end", None)])
        self.assertEqual((ev[0]["stage_id"], ev[0]["source"], ev[0]["slurm_jobid"], ev[0]["interval_s"]), ("dft_128atom_test", "omnistat", "777", 10))
        self.assertEqual((ev[1]["step"], ev[1]["npool"], ev[2]["rc"]), ("kconv_k4", "8", "134"))
        self.assertTrue((k / "telemetry" / "777" / "heartbeat.jsonl").exists())
        calls = [c for c in self.log.read_text().splitlines() if c.startswith("wrapper usermode")]
        self.assertTrue(calls[0].endswith("--start --interval 10 --pushinterval 1.0000") and calls[-1].endswith("--stopserver"), calls)

    def test_failed_collector_does_not_change_the_job(self) -> None:
        r, k = self.run_job("broken", AI4S_TELEMETRY="omnistat", OMNISTAT_MODULE="omnistat/does-not-matter", FAKE_CFG="/nonexistent/site.config")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("convergence has been achieved", (k / "k4" / "pw.out").read_text())
        start = json.loads((k / "telemetry" / "777" / "events.jsonl").read_text().splitlines()[0])
        self.assertEqual(start["source"], "none")
        self.assertIn("reason", start)

    def test_missing_helper_is_harmless(self) -> None:
        r, k = self.run_job("nohelper", AI4S_TELEMETRY="omnistat", AI4S_TELEMETRY_HELPER=str(self.tmp / "nope.sh"))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("JOB DONE", (k / "k4" / "pw.out").read_text())
        self.assertFalse((k / "telemetry").exists())


if __name__ == "__main__":
    unittest.main()
