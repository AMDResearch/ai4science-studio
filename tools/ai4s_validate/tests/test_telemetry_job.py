"""tools/hpc/telemetry_job.sh: runs the stage command, passes its arguments and exit code through, and is a no-op wrapper with telemetry off (no compute)."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ai4s_validate import campaign_render
from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
WRAPPER = REAL / "tools" / "hpc" / "telemetry_job.sh"


class TelemetryJobWrapper(unittest.TestCase):
    def run_wrapper(self, *cmd: str, **env: str) -> subprocess.CompletedProcess:
        base = {k: v for k, v in os.environ.items() if not k.startswith(("AI4S_", "SLURM_"))}
        return subprocess.run(["bash", str(WRAPPER), *cmd], env={**base, "AI4S_REPO_ROOT": str(REAL), **env}, capture_output=True, text=True, timeout=60)

    def test_exit_code_and_arguments_pass_through(self) -> None:
        self.assertEqual(self.run_wrapper("sh", "-c", "exit 3").returncode, 3)
        ok = self.run_wrapper("sh", "-c", 'echo "$1|$2"', "sh", "a b", "c")
        self.assertEqual((ok.returncode, ok.stdout.strip()), (0, "a b|c"))

    def test_telemetry_off_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r = self.run_wrapper("true", AI4S_TELEMETRY="none", AI4S_TELEMETRY_ROOT=str(Path(td) / "telemetry"), SLURM_JOB_ID="4242")
            self.assertEqual(r.returncode, 0)
            self.assertFalse((Path(td) / "telemetry").exists())

    def test_missing_module_command_is_taken_from_the_shell_profile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            init = Path(td) / "init.sh"
            init.write_text(f'touch "{td}/sourced"\n')
            env = {k: v for k, v in os.environ.items() if not k.startswith(("AI4S_", "SLURM_", "BASH_FUNC_", "BASH_ENV"))}
            r = subprocess.run(["bash", str(WRAPPER), "true"], env={**env, "AI4S_REPO_ROOT": str(REAL), "AI4S_SHELL_PROFILE": str(init)},
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((Path(td) / "sourced").exists())

    def test_requires_repo_root(self) -> None:
        r = subprocess.run(["bash", str(WRAPPER), "true"], env={"PATH": os.environ["PATH"]}, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("AI4S_REPO_ROOT", r.stderr)

    def test_launcher_wraps_every_job_it_submits_itself(self) -> None:
        lines = (REAL / "tools" / "hpc" / "campaign_launch.sh").read_text().splitlines()
        submits = [line for line in lines if line.lstrip().startswith(('exec "${cmd[@]}"', 'job="$("${sb[@]}"'))]
        self.assertEqual(len(submits), 2, submits)
        for line in submits:
            self.assertIn('${wrap[@]+"${wrap[@]}"}', line)

    def test_every_stage_script_that_submits_a_job_can_wrap_it(self) -> None:
        for f in sorted((REAL / "campaigns" / "w-alloy-lux" / "stages").glob("*.sh")):
            text = f.read_text()
            if re.search(r"^[^#\n]*\bsbatch --parsable", text, re.M):
                self.assertIn("ai4s_job_wrap ", text, f.name)
                self.assertIn("AI4S_JOB_WRAP[@]", text, f.name)


class TelemetrySetting(unittest.TestCase):
    SITE = {"telemetry": {"default": "omnistat", "omnistat": {"interval_s": 10},
                          "placements": {"login": {"supports": [], "reason": "login node"}, "lux_compute": {"supports": ["omnistat"]}}}}
    STAGES = [{"id": "offline_checks", "mode": "login", "compute": False}, {"id": "finetune", "mode": "login", "compute": True},
              {"id": "active_learning", "mode": "wrapper", "compute": True},
              {"id": "short_job", "mode": "wrapper", "compute": True, "telemetry": {"omnistat": False, "reason": "runs under a minute"}}]

    def effective(self, site: dict, campaign: dict) -> dict:
        return {r["stage"]: r["effective"] for r in campaign_render.telemetry_listing(site, campaign)}

    def test_site_default_reaches_stages_that_submit_jobs(self) -> None:
        self.assertEqual(self.effective(self.SITE, {"stages": self.STAGES}),
                         {"offline_checks": "none", "finetune": "omnistat", "active_learning": "omnistat", "short_job": "none"})

    def test_campaign_default_overrides_site(self) -> None:
        got = self.effective(self.SITE, {"telemetry": {"default": "none"}, "stages": self.STAGES})
        self.assertEqual(set(got.values()), {"none"})

    def test_render_prints_one_stage(self) -> None:
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "ai4s_validate.campaign_render", str(REAL / "campaigns" / "w-alloy-lux" / "campaign.yaml"), "telemetry", "finetune"],
                           cwd=REAL / "tools", capture_output=True, text=True, timeout=120)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "omnistat 5"))


if __name__ == "__main__":
    unittest.main()
