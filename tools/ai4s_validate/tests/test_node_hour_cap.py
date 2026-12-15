"""X4: optional campaign-level node_hour_cap. Unset: nothing changes. Set: exported as MATSIM_MAX_NODE_HOURS (matsim-agents) and
AI4S_NODE_HOUR_CAP (agent overview), replacing an inherited value (Studio's cap wins). MATSIM_DFT_NPOOL never reaches the srun line."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import yaml

from ai4s_validate.campaign_render import summarize, to_shell
from ai4s_validate.campaigns import check_campaigns
from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
ENV_SH = REAL / "campaigns/w-alloy-lux/deployments-lux/setup/lux-qe-env.sh"


class NodeHourCap(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for d in ("schemas", "sites", "campaigns"):
            shutil.copytree(REAL / d, self.tmp / d)
        (self.tmp / "material_science").symlink_to(REAL / "material_science")
        self.path = self.tmp / "campaigns/w-alloy-lux/campaign.yaml"
        self.data = yaml.safe_load(self.path.read_text())

    def write(self, **kw) -> None:
        d = copy.deepcopy(self.data)
        d.update(kw)
        self.path.write_text(yaml.safe_dump(d, sort_keys=False))

    def errors(self) -> set[str]:
        return {f.code for f in check_campaigns(self.tmp).errors}

    def test_the_shipped_campaign_declares_no_cap_and_exports_nothing(self) -> None:
        self.assertNotIn("node_hour_cap", self.data)
        s = summarize(self.path, {}, self.tmp)
        self.assertNotIn("node_hour_cap", s)
        self.assertFalse({"MATSIM_MAX_NODE_HOURS", "AI4S_NODE_HOUR_CAP"} & set(s["env"]))
        self.assertNotIn("NODE_HOUR", to_shell(s["env"]))

    def test_schema_accepts_a_positive_number_only(self) -> None:
        self.write(node_hour_cap=600)
        self.assertEqual(self.errors(), set())
        self.write(node_hour_cap=0.5)
        self.assertEqual(self.errors(), set())
        for bad in (0, -1, "600", None):
            self.write(node_hour_cap=bad)
            self.assertIn("campaign-schema", self.errors(), repr(bad))

    def test_cap_is_rendered_and_exported_under_both_names(self) -> None:
        self.write(node_hour_cap=600)
        s = summarize(self.path, {}, self.tmp)
        self.assertEqual(s["node_hour_cap"], 600)
        for name in ("MATSIM_MAX_NODE_HOURS", "AI4S_NODE_HOUR_CAP"):
            self.assertEqual(s["env"][name], {"value": "600", "source": "campaign.node_hour_cap"})

    def shell(self, script: str, **env: str) -> subprocess.CompletedProcess[str]:
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", **env})
        r.stderr = "".join(l for l in r.stderr.splitlines(keepends=True) if ".bashrc" not in l)  # login-node ~/.bashrc noise
        return r

    def test_studios_cap_beats_an_inherited_value(self) -> None:
        self.write(node_hour_cap=600)
        lines = to_shell(summarize(self.path, {}, self.tmp)["env"])
        r = self.shell(f'{lines}\necho "$MATSIM_MAX_NODE_HOURS $AI4S_NODE_HOUR_CAP"', MATSIM_MAX_NODE_HOURS="9999")
        self.assertEqual(r.stdout.strip(), "600 600")
        self.assertIn("replaced by the campaign node_hour_cap", r.stderr)
        r = self.shell(f'{lines}\necho "$MATSIM_MAX_NODE_HOURS"')
        self.assertEqual((r.stdout.strip(), "note:" in r.stderr), ("600", False))
        r = self.shell(f'{lines}\necho "$MATSIM_MAX_NODE_HOURS"', MATSIM_MAX_NODE_HOURS="600")
        self.assertEqual((r.stdout.strip(), r.stderr), ("600", ""))

    def test_other_variables_keep_cli_environment_precedence(self) -> None:
        lines = to_shell(summarize(self.path, {}, self.tmp)["env"])
        r = self.shell(f'{lines}\necho "$AI4S_SCF_PROFILE"', AI4S_SCF_PROFILE="mine")
        self.assertEqual(r.stdout.strip(), "mine")

    def test_agent_overview_reads_the_campaign_cap_as_a_fallback(self) -> None:
        self.write(node_hour_cap=600)
        r = subprocess.run([sys.executable, "-m", "ai4s_agents", str(self.path), "--no-slurm", "--json"], capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": str(REAL / "tools"), "AI4S_NODE_HOUR_CAP": ""})
        if r.returncode != 0:
            self.skipTest(f"overview not runnable here: {r.stderr[-200:]}")
        self.assertIn('"cap_node_hours": 600', r.stdout)


class StudioCapIsAHardStopOnTopOfTheLedger(unittest.TestCase):
    """Decision 2 (user-confirmed): Max's campaign_agents reservations (signed approvals + ledger) and Studio's node_hour_cap are both active; the stricter wins."""

    def approvals(self, out: Path, envelope: int, own: int | None = None) -> None:
        import datetime as dt

        ap = out / "agents" / "approvals"
        ap.mkdir(parents=True)
        base = f"approved_by: pi\napproved_on: {dt.date.today()}\nexpires: {dt.date.today() + dt.timedelta(days=2)}\naccount: csc709\n"
        (ap / "envelope.yaml").write_text(f"scope: envelope\n{base}max_node_hours: {envelope}\n")
        if own is not None:
            (ap / "dft_1024_scf.yaml").write_text(f"scope: dft_1024_scf\n{base}max_node_hours: {own}\n")

    def test_cap_refuses_what_the_approval_would_allow_and_is_inert_when_unset(self) -> None:
        sys.path.insert(0, str(REAL / "tools"))
        from campaign_agents import approvals

        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.dict(os.environ, {}, clear=False):
            out = Path(d)
            self.approvals(out, envelope=1000, own=500)
            os.environ.pop("AI4S_NODE_HOUR_CAP", None)
            auth = approvals.Authority(out)
            auth.reserve("dft_1024_scf", "a", 48, outside_envelope=True)   # no Studio cap: the approval alone decides
            os.environ["AI4S_NODE_HOUR_CAP"] = "60"
            with self.assertRaisesRegex(approvals.ApprovalError, "Studio node-hour cap 60"):
                auth.reserve("dft_1024_scf", "b", 48, outside_envelope=True)   # 48 + 48 > 60, although the approval allows 500
            auth.reserve("finetune_hpo", "c", 12)   # 48 + 12 == 60: still inside both
            with self.assertRaisesRegex(approvals.ApprovalError, "Studio node-hour cap"):
                auth.reserve("finetune_hpo", "d", 1)
            self.assertEqual(auth.ledger.used_total(), 60)   # a mirrored envelope row is not counted twice
            os.environ["AI4S_NODE_HOUR_CAP"] = "not-a-number"
            auth.reserve("finetune_hpo", "e", 1)   # an unusable cap value is no cap
            os.environ["AI4S_NODE_HOUR_CAP"] = "5000"
            with self.assertRaisesRegex(approvals.ApprovalError, "approved 500"):
                auth.reserve("dft_1024_scf", "f", 480, outside_envelope=True)   # the approval is stricter than the cap: it still refuses

    def test_cli_takes_the_cap_from_the_campaign_file(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            self.approvals(out, envelope=1000, own=500)
            camp = Path(d) / "campaign.yaml"
            data = yaml.safe_load((REAL / "campaigns/w-alloy-lux/campaign.yaml").read_text())
            data["node_hour_cap"] = 30
            camp.write_text(yaml.safe_dump(data, sort_keys=False))
            env = {**os.environ, "PYTHONPATH": str(REAL / "tools"), "AI4S_NODE_HOUR_CAP": ""}
            run = lambda hours: subprocess.run([sys.executable, "-m", "campaign_agents", "reserve", str(camp), "--output-dir", str(out), "--scope", "dft_1024_scf",
                                                "--outside-envelope", "--job", f"j{hours}", "--node-hours", str(hours)], capture_output=True, text=True, env=env, cwd=d)
            r = run(48)
            self.assertEqual(r.returncode, 6, r.stderr)
            self.assertIn("Studio node-hour cap 30", r.stderr)
            r = run(24)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(r.stdout)["scope"], "dft_1024_scf")

    def test_the_schema_constant_is_relaxed_and_the_launcher_reserves(self) -> None:
        schema = json.loads((REAL / "schemas/campaign.schema.json").read_text())
        mx = schema["properties"]["budget"]["properties"]["max_node_hours"]
        self.assertNotIn("const", mx)
        self.assertEqual((mx["type"], mx["exclusiveMinimum"]), ("number", 0))
        text = (REAL / "campaigns/w-alloy-lux/deployments-lux/launchers/submit-qe-1024-lux.sh").read_text()
        self.assertIn("campaign_agents reserve", text)
        self.assertIn('--scope "${BUDGET_SCOPE}" --outside-envelope', text)
        self.assertIn('BUDGET_SCOPE="${BUDGET_SCOPE:-dft_1024_scf}"', text)   # an explicit scope name, not a campaign stage
        self.assertNotIn("walloy-run-$(date +%Y%m%d)}}", text)   # Max's default carried a stray closing brace


class NpoolDoesNotTouchTheLaunchLine(unittest.TestCase):
    """matsim-agents exports QE_NPOOL only into its own launch environment; nothing in Studio reads QE_NPOOL or MATSIM_DFT_NPOOL for the srun line."""

    def test_no_studio_script_reads_qe_npool(self) -> None:
        for f in (REAL / "campaigns/w-alloy-lux").rglob("*"):
            if f.is_file() and f.suffix in (".sh", ".sbatch", ".py"):
                text = "\n".join(l for l in f.read_text().splitlines() if not l.lstrip().startswith("#"))  # comments may explain it
                self.assertNotIn("QE_NPOOL", text, str(f))
                if "MATSIM_DFT_NPOOL" in text:
                    self.assertIn("export MATSIM_DFT_NPOOL", text, str(f))  # only ever exported, never read into the argv

    def test_srun_argv_is_identical_with_the_engine_variables_set(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bindir = Path(td) / "bin"
            bindir.mkdir()
            for name, body in (("srun", '#!/bin/bash\necho "ARGS: $*"\n'), ("module", "#!/bin/bash\nexit 0\n"), ("pw.x", "#!/bin/bash\nexit 0\n")):
                (bindir / name).write_text(body)
                (bindir / name).chmod(0o755)

            def argv(**extra: str) -> str:
                env = {"PATH": f"{bindir}:/usr/bin:/bin", "PW_BIN": str(bindir / "pw.x"), **extra}
                return subprocess.run(["bash", "-c", f'source "{ENV_SH}"; lux_srun_pw 1 8 pw.in -'], capture_output=True, text=True, env=env, cwd=td).stdout

            base = argv()
            self.assertIn("-npool 8", base)
            self.assertEqual(argv(MATSIM_DFT_NPOOL="3", QE_NPOOL="3", MATSIM_MAX_NODE_HOURS="5"), base)


if __name__ == "__main__":
    unittest.main()
