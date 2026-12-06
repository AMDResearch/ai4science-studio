"""Consumer-driven contract test (S9a): the matsim-agents surfaces AI4Science Studio consumes still exist.

Skipped unless MATSIM_AGENTS_REPO points at a matsim-agents checkout (Python-level checks also need MATSIM_PY, a python with
matsim_agents deps). Run: `make regress-engine`. Nothing here runs pw.x, Slurm or a GPU. The matsim-agents-side twin (S9b,
tests/test_studio_contract.py on a matsim-agents branch) is a separate step; keep both lists in sync.

Surfaces (campaigns/w-alloy-lux stages and deployments-lux launchers use these):
  - scripts/qe_kpoint_convergence.py prepare --campaign --out --scf-profile     (prepare-walloy-lux.sh kconv)
  - FullSupercellCampaign.from_yaml / .with_scf_profile(name)                    (prepare-walloy-lux.sh full)
  - prepare_campaign(cfg, root, *, git_revision=)                                (prepare-walloy-lux.sh full)
  - matsim_agents.cli:app                                                        (stages/_common.sh `matsim_agents` helper)
  - qe_relax.parse_pw_stdout                                                     (the matsim-agents pw.out parser, B8)
  - qe_scf_profiles.SCF_PROFILES with the campaign's engine.scf_profile name
  - examples/fusion_bcc_1024/{application,campaign}.yaml                         (campaign.yaml engine.application/workflow_config)
  - the three offline pytest files run by stages/offline_checks.sh
"""
from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
ENGINE = os.environ.get("MATSIM_AGENTS_REPO")
MATSIM_PY = os.environ.get("MATSIM_PY")
OFFLINE_TESTS = ("tests/test_applications.py", "tests/test_full_supercell_campaign.py", "tests/test_radiation_e2e_synthetic.py")


def _py(code: str) -> subprocess.CompletedProcess[str]:
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": f"{ENGINE}/src", "PYTHONDONTWRITEBYTECODE": "1", "HOME": os.environ.get("HOME", "/")}
    return subprocess.run([MATSIM_PY, "-c", code], env=env, capture_output=True, text=True, timeout=300)


@unittest.skipUnless(ENGINE and Path(ENGINE, "src", "matsim_agents").is_dir(), "MATSIM_AGENTS_REPO not set: matsim-agents contract not checked")
class EngineFiles(unittest.TestCase):
    def test_offline_pytest_files_exist(self) -> None:
        for rel in OFFLINE_TESTS:
            self.assertTrue(Path(ENGINE, rel).is_file(), f"matsim-agents file missing (stages/offline_checks.sh runs it): {rel}")

    def test_campaign_declared_engine_files_exist(self) -> None:
        eng = yaml.safe_load((REPO / "campaigns/w-alloy-lux/campaign.yaml").read_text())["engine"]
        for key in ("application", "workflow_config"):
            self.assertTrue(Path(ENGINE, eng[key]).is_file(), f"engine.{key} does not exist at the matsim-agents checkout: {eng[key]}")

    def test_kpoint_script_and_profile_module_exist(self) -> None:
        self.assertTrue(Path(ENGINE, "scripts/qe_kpoint_convergence.py").is_file())
        self.assertTrue(Path(ENGINE, "src/matsim_agents/backends/dft/qe_scf_profiles.py").is_file())


@unittest.skipUnless(ENGINE and MATSIM_PY and os.access(MATSIM_PY, os.X_OK), "MATSIM_AGENTS_REPO and MATSIM_PY not both set: matsim-agents python contract not checked")
class EnginePython(unittest.TestCase):
    def test_prepare_help_has_scf_profile(self) -> None:
        env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": f"{ENGINE}/src", "PYTHONDONTWRITEBYTECODE": "1", "HOME": os.environ.get("HOME", "/")}
        r = subprocess.run([MATSIM_PY, f"{ENGINE}/scripts/qe_kpoint_convergence.py", "prepare", "--help"], env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        for opt in ("--campaign", "--out", "--scf-profile"):
            self.assertIn(opt, r.stdout, f"`prepare --help` lost {opt}")

    def test_with_scf_profile_and_prepare_campaign_signatures(self) -> None:
        r = _py(
            "import inspect\n"
            "from matsim_agents.workflows.full_supercell_campaign import FullSupercellCampaign, prepare_campaign\n"
            "assert hasattr(FullSupercellCampaign, 'from_yaml')\n"
            "p = list(inspect.signature(FullSupercellCampaign.with_scf_profile).parameters)\n"
            "assert p == ['self', 'name'], p\n"
            "s = inspect.signature(prepare_campaign)\n"
            "assert list(s.parameters)[:2] == ['cfg', 'root'], list(s.parameters)\n"
            "assert s.parameters['git_revision'].kind is inspect.Parameter.KEYWORD_ONLY\n"
            "print('ok')\n"
        )
        self.assertEqual(r.returncode, 0, r.stderr[-800:])

    def test_cli_app_and_pw_parser_importable(self) -> None:
        r = _py("from matsim_agents.cli import app\nassert callable(app)\n"
                "from matsim_agents.backends.dft.qe_relax import parse_pw_stdout\nassert callable(parse_pw_stdout)\nprint('ok')\n")
        self.assertEqual(r.returncode, 0, r.stderr[-800:])

    def test_campaign_scf_profile_name_is_known(self) -> None:
        name = yaml.safe_load((REPO / "campaigns/w-alloy-lux/campaign.yaml").read_text())["engine"].get("scf_profile")
        if not name:
            self.skipTest("campaign selects no SCF profile")
        r = _py(f"from matsim_agents.backends.dft.qe_scf_profiles import SCF_PROFILES\nassert {name!r} in SCF_PROFILES, sorted(SCF_PROFILES)\nprint('ok')\n")
        self.assertEqual(r.returncode, 0, r.stderr[-800:])


if __name__ == "__main__":
    unittest.main()
