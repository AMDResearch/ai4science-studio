"""The Slurm account default (csc709) stays a per-job PARAMETER, never an #SBATCH literal."""
from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from ai4s_validate.campaign_render import load_layers, render_env
from ai4s_validate.campaigns import check_campaigns
from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
CAMPAIGN = REAL / "campaigns" / "w-alloy-lux" / "campaign.yaml"
LAUNCH = REAL / "tools" / "hpc" / "campaign_launch.sh"
PSEUDO_DEFAULT = "/lustre/orion/csc709/proj-shared/ashwinaji/ai4science/matsim-eval/pslibrary-1.0.0-pbe-paw"
SBATCH_ACCT = re.compile(r"^\s*#SBATCH\s+(?:-A|--account)(?:=|\s+)(\S+)")


class SiteDefault(unittest.TestCase):
    def test_default_is_csc709_and_allowlist_adds_lrn130_only(self) -> None:
        acct = yaml.safe_load((REAL / "sites" / "lux.yaml").read_text())["scheduler"]["account"]
        self.assertEqual(acct["param"], "ACCOUNT")
        self.assertEqual(acct["default"], "csc709")
        self.assertEqual(acct["allowed"], ["ven136", "csc709", "lrn130"])
        self.assertEqual(check_campaigns(REAL).errors, [])

    def test_default_outside_allowlist_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for d in ("schemas", "sites", "campaigns"):
                shutil.copytree(REAL / d, tmp / d)
            (tmp / "material_science").symlink_to(REAL / "material_science")
            p = tmp / "sites" / "lux.yaml"
            data = yaml.safe_load(p.read_text())
            data["scheduler"]["account"]["default"] = "lrn999"
            p.write_text(yaml.safe_dump(data, sort_keys=False))
            self.assertIn("site-account-default", {f.code for f in check_campaigns(tmp).errors})

    def test_no_sbatch_account_literal_in_scripts(self) -> None:
        bad = []
        for base in ("campaigns", "tools", "material_science"):
            for path in (REAL / base).rglob("*"):
                if path.suffix not in (".sh", ".sbatch") or not path.is_file():
                    continue
                for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                    m = SBATCH_ACCT.match(line)
                    if m and not m.group(1).startswith(("YOUR_ACCOUNT", "$", chr(34) + "$")):
                        bad.append(f"{path.relative_to(REAL)}:{n}: {line.strip()}")
        self.assertEqual(bad, [])


class PseudoLabel(unittest.TestCase):
    def env(self, environ: dict[str, str]) -> dict:
        site, campaign = load_layers(CAMPAIGN)
        return render_env(site, campaign, {"default": None, "used": {}}, environ)["MATSIM_PSEUDO_DIR"]

    def test_default_is_csc709_and_labelled_default(self) -> None:
        item = self.env({})
        self.assertEqual(item, {"value": PSEUDO_DEFAULT, "source": "campaign-default"})
        self.assertNotIn("ven136", item["value"])

    def test_env_override_is_labelled_env(self) -> None:
        item = self.env({"MATSIM_PSEUDO_DIR": "/somewhere/else"})
        self.assertEqual(item, {"value": "/somewhere/else", "source": "env:MATSIM_PSEUDO_DIR"})


class LauncherAccount(unittest.TestCase):
    """Dry-run the launcher with a stub `git` that reports the pinned engine commit."""

    def run_launcher(self, args: tuple[str, ...] = (), **extra: str) -> subprocess.CompletedProcess:
        td = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, td, True)
        pin = yaml.safe_load(CAMPAIGN.read_text())["engine"]["commit"]
        bindir = Path(td) / "bin"
        bindir.mkdir()
        git = bindir / "git"
        git.write_text(f'#!/usr/bin/env bash\ncase "$*" in *rev-parse*) echo {pin};; esac\nexit 0\n')
        git.chmod(git.stat().st_mode | stat.S_IXUSR)
        env = {k: v for k, v in os.environ.items() if k not in ("ACCOUNT", "MATSIM_PSEUDO_DIR", "NODES", "WALLTIME")}
        env.update(PATH=f"{bindir}:{env['PATH']}", MATSIM_AGENTS_REPO=td, AI4S_PYTHON=sys.executable, **extra)
        return subprocess.run(["bash", str(LAUNCH), str(CAMPAIGN), *args], env=env, capture_output=True, text=True)

    def test_unset_uses_site_default(self) -> None:
        r = self.run_launcher()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("account: csc709 [site default", r.stdout)
        self.assertIn(f"MATSIM_PSEUDO_DIR={PSEUDO_DEFAULT}  [campaign-default]", r.stdout)

    def test_ven136_accepted_via_env(self) -> None:
        r = self.run_launcher(ACCOUNT="ven136")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("account: ven136 [env $ACCOUNT]", r.stdout)

    def test_lrn130_accepted_via_env_but_is_not_the_default(self) -> None:
        r = self.run_launcher(ACCOUNT="lrn130")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("account: lrn130 [env $ACCOUNT]", r.stdout)

    def test_wrapper_stage_forwards_nodes_and_walltime(self) -> None:
        r = self.run_launcher(("--stage", "active_learning", "--nodes", "6", "--time", "01:00:00"))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertRegex(r.stdout, r"ACCOUNT=\"csc709\" NODES=6 WALLTIME=01:00:00 \S*active_learning_fanout\.sh")

    def test_wrapper_stage_forwards_no_nodes_from_the_campaign(self) -> None:
        # The campaign allocation_nodes (8) is NOT the shape of a wrapper stage: a launch-plan workloads row (e.g. 128 atoms x 4 k-points
        # = 1 node) must apply, so NODES is not forwarded. (The stage's own walltime used to be forwarded here for dft_128atom_test, removed
        # 2026-12-15; active_learning declares none, so no WALLTIME is forwarded either.)
        r = self.run_launcher(("--stage", "active_learning"))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertRegex(r.stdout, r"ACCOUNT=\"csc709\" \S*active_learning_fanout\.sh")
        self.assertNotIn("NODES=", r.stdout.split("wrapper command", 1)[1])

    def test_wrapper_stage_forwards_an_exported_nodes_value(self) -> None:
        r = self.run_launcher(("--stage", "active_learning"), NODES="3")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertRegex(r.stdout, r"ACCOUNT=\"csc709\" NODES=3 \S*active_learning_fanout\.sh")

    def test_wrapper_stage_cli_nodes_wins_over_exported(self) -> None:
        r = self.run_launcher(("--stage", "active_learning", "--nodes", "2"), NODES="3")
        self.assertRegex(r.stdout, r"ACCOUNT=\"csc709\" NODES=2 \S*active_learning_fanout\.sh")

    def test_unlisted_account_rejected(self) -> None:
        r = self.run_launcher(ACCOUNT="lrn999")
        self.assertEqual(r.returncode, 2)
        self.assertIn("not in the site allowlist", r.stderr)

    def test_env_pseudo_dir_label(self) -> None:
        r = self.run_launcher(MATSIM_PSEUDO_DIR="/x/y")
        self.assertIn("MATSIM_PSEUDO_DIR=/x/y  [env:MATSIM_PSEUDO_DIR]", r.stdout)


if __name__ == "__main__":
    unittest.main()
