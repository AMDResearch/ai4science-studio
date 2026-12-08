"""prepare-walloy-lux.sh calls `matsim-agents dft prepare kconv|campaign` with the overlay (fake matsim-agents: proves the command
line and the post-processing, not the engine; the byte-equality of the generated inputs is `make regress-engine` S5a)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
PREP = REAL / "campaigns" / "w-alloy-lux" / "deployments-lux" / "launchers" / "prepare-walloy-lux.sh"

# A fake python: records argv, writes one calculation whose pw.in embeds the pseudo dir, prepared_manifest.json and a workload.json.
FAKE_PY = r'''#!/usr/bin/env python3
import hashlib, json, os, sys
argv = sys.argv[1:]
if argv[:1] == ["-I"]:  # the launcher's own helper snippets (manifest summary, hash refresh): run them with the real python
    os.execv(os.environ["REAL_PY"], [os.environ["REAL_PY"]] + argv)
open(os.environ["FAKE_LOG"], "a").write(json.dumps(argv) + "\n")
if argv[:1] == ["-c"]:
    args = argv[2:]
    assert args[:2] == ["dft", "prepare"], args
    out = args[args.index("--output-dir") + 1]
    os.makedirs(os.path.join(out, "k4"), exist_ok=True)
    text = "pseudo_dir = '%s'\n" % os.environ["MATSIM_PSEUDO_DIR"]
    open(os.path.join(out, "k4", "pw.in"), "w").write(text)
    h = hashlib.sha256(text.encode()).hexdigest()
    json.dump({"input": {"path": "pw.in", "sha256": h}, "overrides": []}, open(os.path.join(out, "k4", "workload.json"), "w"))
    json.dump({"calculations": [{"calc_id": "k4", "kind": "k-convergence", "atoms": 128, "status": "PREPARED", "calc_dir": "k4",
                                 "pw_in": "k4/pw.in", "pw_in_sha256": h, "workload_json": "k4/workload.json"}]},
              open(os.path.join(out, "prepared_manifest.json"), "w"))
else:  # legacy: scripts/qe_kpoint_convergence.py prepare --out DIR
    out = argv[argv.index("--out") + 1]
    os.makedirs(os.path.join(out, "k4"), exist_ok=True)
    open(os.path.join(out, "k4", "pw.in"), "w").write("legacy\n")
'''


class PrepareVerb(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        eng = self.tmp / "engine"
        (eng / "examples" / "fusion_bcc_1024").mkdir(parents=True)
        (eng / "scripts").mkdir()
        (eng / "scripts" / "qe_kpoint_convergence.py").write_text("")
        (eng / "examples" / "fusion_bcc_1024" / "campaign.yaml").write_text("campaign_id: wtacrvhfmo-1024\nqe: {}\n")
        (self.tmp / "pseudo").mkdir()
        (self.tmp / "pseudo" / "W.UPF").write_text("x")
        py = self.tmp / "fakepy"
        py.write_text(FAKE_PY)
        py.chmod(0o755)
        self.eng, self.py, self.log = eng, py, self.tmp / "log"

    def run_prep(self, mode: str = "kconv", **extra: str) -> subprocess.CompletedProcess[str]:
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("ACCOUNT", "QOS", "WALLTIME", "AI4S_", "LAUNCH_PLAN", "BASH_FUNC_", "BASH_ENV", "PREP_"))}
        env.update(MATSIM_AGENTS_REPO=str(self.eng), MATSIM_PY=str(self.py), MATSIM_PSEUDO_DIR=str(self.tmp / "pseudo"),
                   FAKE_LOG=str(self.log), REAL_PY=sys.executable, TMPDIR=str(self.tmp), PREP_LOCAL="0", AI4S_SCF_PROFILE="hard-metal-conservative")
        env.update(extra)
        return subprocess.run(["bash", str(PREP), mode, str(self.tmp / "out")], env=env, capture_output=True, text=True, timeout=120)

    def argv(self) -> list[str]:
        return json.loads(self.log.read_text().splitlines()[-1])

    def test_kconv_calls_the_verb_with_the_overlay(self) -> None:
        r = self.run_prep("kconv", ACCOUNT="acct1", QOS="q1", WALLTIME="01:02:03")
        self.assertEqual(r.returncode, 0, r.stderr)
        a = self.argv()
        self.assertEqual(a[2:5], ["dft", "prepare", "kconv"])
        self.assertEqual(a[a.index("--workflow-config") + 1], str(self.eng / "examples/fusion_bcc_1024/campaign.yaml"))
        self.assertEqual(a[a.index("--scf-profile") + 1], "hard-metal-conservative")
        sets = [a[i + 1] for i, x in enumerate(a) if x == "--set"]
        self.assertEqual(sets, ["campaign_id=wtacrvhfmo-1024-lux", "slurm.account=acct1", "slurm.qos=q1", "slurm.walltime=01:02:03",
                                "slurm.job_name=qe-1024-lux", "qe.conv_thr_ry=1.0e-9"])
        self.assertIn("k4 k-convergence 128 PREPARED", r.stdout)

    def test_full_mode_uses_campaign_verb(self) -> None:
        self.assertEqual(self.run_prep("full").returncode, 0)
        self.assertEqual(self.argv()[2:5], ["dft", "prepare", "campaign"])

    def test_no_account_literal_when_none_is_known(self) -> None:
        self.assertEqual(self.run_prep("kconv").returncode, 0)  # no ACCOUNT, no AI4S_PYTHON: the account override is simply absent
        self.assertFalse([x for x in self.argv() if x.startswith("slurm.account")])
        text = PREP.read_text()
        for acct in ("csc709", "ven136", "lrn130"):
            self.assertNotIn(acct, text)

    def test_account_defaults_to_the_site_default_via_the_renderer(self) -> None:
        r = self.run_prep("kconv", AI4S_PYTHON=sys.executable)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("slurm.account=csc709", self.argv())  # sites/lux.yaml scheduler.account.default

    def test_overrides_can_be_replaced_by_env(self) -> None:
        self.assertEqual(self.run_prep("kconv", AI4S_QE_CONV_THR_RY="1.0e-8", AI4S_PREP_CAMPAIGN_ID="x-1", AI4S_PREP_JOB_NAME="j").returncode, 0)
        a = self.argv()
        for want in ("qe.conv_thr_ry=1.0e-8", "campaign_id=x-1", "slurm.job_name=j"):
            self.assertIn(want, a)

    def test_legacy_switch_restores_the_old_call(self) -> None:
        cfg = self.tmp / "old.yaml"
        cfg.write_text("x: 1\n")
        r = self.run_prep("kconv", AI4S_PREPARE_LEGACY="1", CAMPAIGN=str(cfg))
        self.assertEqual(r.returncode, 0, r.stderr)
        a = self.argv()
        self.assertIn(str(self.eng / "scripts/qe_kpoint_convergence.py"), a)
        self.assertEqual(a[a.index("--campaign") + 1], str(cfg))
        self.assertNotIn("--set", a)
        self.assertFalse((self.tmp / "out" / "prepared_manifest.json").exists())

    def test_node_local_generation_rewrites_the_path_and_refreshes_the_hashes(self) -> None:
        r = self.run_prep("kconv", PREP_LOCAL="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        tgz = self.tmp / "out.tgz"
        self.assertTrue(tgz.exists())
        x = self.tmp / "x"
        x.mkdir()
        subprocess.run(["tar", "-xzf", str(tgz), "-C", str(x), "--strip-components=1"], check=True)
        text = (x / "k4" / "pw.in").read_text()
        self.assertIn(str(self.tmp / "pseudo"), text)  # the FINAL pseudo dir, not the node-local copy
        self.assertNotIn("walloy-prep", text)
        import hashlib
        h = hashlib.sha256(text.encode()).hexdigest()
        man = json.loads((x / "prepared_manifest.json").read_text())["calculations"][0]
        self.assertEqual(man["pw_in_sha256"], h)
        self.assertEqual(json.loads((x / "k4" / "workload.json").read_text())["input"]["sha256"], h)
        self.assertEqual(man["pw_in"], "k4/pw.in")  # relative paths survive the tarball


if __name__ == "__main__":
    unittest.main()
