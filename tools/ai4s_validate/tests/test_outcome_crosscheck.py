"""X3: lux_converged cross-checks the pw.out grep verdict against matsim-agents' outcome.json (beside pw.out) and logs a mismatch, but the
grep verdict stands for this cycle; lux_write_outcome asks matsim-agents for the file after the job and tolerates every failure."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
ENV_SH = REAL / "campaigns/w-alloy-lux/deployments-lux/setup/lux-qe-env.sh"
FIX = REAL / "tests/fixtures/pwout-outcome"
FLAT = REAL / "tests/fixtures/pwout"


def _err(text: str) -> str:  # a login-node ~/.bashrc may print noise even with a clean environment; keep only what the script wrote
    return "".join(l for l in text.splitlines(keepends=True) if ".bashrc" not in l)


def run(fn: str, path: Path, **env: str) -> tuple[int, str]:
    e = {"PATH": "/usr/bin:/bin", **env}
    r = subprocess.run(["bash", "-c", f'source "{ENV_SH}"; {fn} "$1"; echo "rc=$?"', "x", str(path)], capture_output=True, text=True, env=e)
    return int(r.stdout.strip().rsplit("rc=", 1)[1]), _err(r.stderr)


class CrossCheck(unittest.TestCase):
    def test_agreeing_outcome_is_silent(self) -> None:
        for case, rc in (("agree-converged", 0), ("agree-unconverged", 1), ("agree-failed", 1)):
            got, err = run("lux_converged", FIX / case / "pw.out")
            self.assertEqual((got, err), (rc, ""), case)

    def test_absent_outcome_falls_back_to_the_grep_silently(self) -> None:
        for f, rc in (("ok/kconv-k4.pw.out", 0), ("fail/failed-459460.pw.out", 1), ("synthetic/jobdone-no-conv.pw.out", 1)):
            self.assertEqual(run("lux_converged", FLAT / f), (rc, ""), f)

    def test_mismatch_is_logged_and_the_grep_verdict_stands(self) -> None:
        got, err = run("lux_converged", FIX / "mismatch-outcome-says-converged" / "pw.out")
        self.assertEqual(got, 1)  # pw.out is not converged: legacy verdict kept although outcome.json says converged
        self.assertIn("LUX-VERDICT-MISMATCH", err)
        self.assertIn("scf_converged=true", err)
        got, err = run("lux_converged", FIX / "mismatch-outcome-says-unconverged" / "pw.out")
        self.assertEqual(got, 0)  # pw.out converged: kept although outcome.json says not
        self.assertIn("scf_converged=false", err)

    def test_mismatch_never_fails_lux_pw_ok_differently(self) -> None:
        got, _ = run("lux_pw_ok", FIX / "mismatch-outcome-says-unconverged" / "pw.out")
        legacy, _ = run("lux_pw_ok", FLAT / "ok/kconv-k4.pw.out")
        self.assertEqual(got, legacy)

    def test_outcome_without_the_field_is_ignored(self) -> None:
        self.assertEqual(run("lux_converged", FIX / "no-scf-field" / "pw.out"), (0, ""))

    def test_crosscheck_can_be_switched_off(self) -> None:
        got, err = run("lux_converged", FIX / "mismatch-outcome-says-converged" / "pw.out", AI4S_OUTCOME_CROSSCHECK="0")
        self.assertEqual((got, err), (1, ""))

    def test_job_ok_and_pw_ok_are_unchanged_by_outcome_json(self) -> None:
        for case in sorted(p.name for p in FIX.iterdir() if p.is_dir()):
            with_oc, _ = run("lux_pw_ok", FIX / case / "pw.out")
            with tempfile.TemporaryDirectory() as td:
                (Path(td) / "pw.out").write_bytes((FIX / case / "pw.out").read_bytes())
                without, _ = run("lux_pw_ok", Path(td) / "pw.out")
            self.assertEqual(with_oc, without, case)


class WriteOutcome(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.py = self.tmp / "fakepy"
        self.py.write_text('#!/bin/bash\necho "$PYTHONPATH|$*" > "${FAKE_LOG}"\n[[ -z "${FAKE_FAIL:-}" ]] || exit 3\n')
        self.py.chmod(0o755)
        (self.tmp / "calc").mkdir()

    def call(self, **env: str) -> tuple[int, str]:
        e = {"PATH": "/usr/bin:/bin", "FAKE_LOG": str(self.tmp / "log"), **env}
        r = subprocess.run(["bash", "-c", f'source "{ENV_SH}"; lux_write_outcome "{self.tmp}/calc" 134; echo "rc=$?"'], capture_output=True, text=True, env=e)
        return int(r.stdout.strip().rsplit("rc=", 1)[1]), _err(r.stderr)

    def test_calls_the_verb_with_the_return_code(self) -> None:
        rc, err = self.call(MATSIM_PY=str(self.py), PROJECT_ROOT="/eng")
        self.assertEqual((rc, err), (0, ""))
        line = (self.tmp / "log").read_text()
        self.assertTrue(line.startswith("/eng/src|"), line)
        self.assertIn(f"dft write-outcome {self.tmp}/calc --return-code 134", line)

    def test_failure_and_missing_python_are_tolerated(self) -> None:
        rc, err = self.call(MATSIM_PY=str(self.py), PROJECT_ROOT="/eng", FAKE_FAIL="1")
        self.assertEqual(rc, 0)
        self.assertIn("tolerated", err)
        rc, err = self.call()
        self.assertEqual(rc, 0)
        self.assertIn("no outcome.json", err)

    def test_can_be_switched_off(self) -> None:
        rc, err = self.call(MATSIM_PY=str(self.py), PROJECT_ROOT="/eng", AI4S_WRITE_OUTCOME="0")
        self.assertEqual((rc, err), (0, ""))
        self.assertFalse((self.tmp / "log").exists())

    def test_both_job_scripts_write_the_outcome_before_the_verdict(self) -> None:
        for name in ("qe_kconv_job.sbatch", "qe_1024_job.sbatch"):
            text = (REAL / "campaigns/w-alloy-lux/deployments-lux/campaigns/qe-1024" / name).read_text()
            self.assertIn("lux_write_outcome", text, name)
            self.assertLess(text.index("lux_write_outcome"), text.index("lux_pw_ok pw.out"), name)


if __name__ == "__main__":
    unittest.main()
