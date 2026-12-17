"""A4: lux_pw_ok is a wrapper over lux_job_ok (process health) and lux_converged; verdicts equal the pre-split function on every fixture."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
ENV_SH = REAL / "campaigns/w-alloy-lux/deployments-lux/setup/lux-qe-env.sh"
FIXTURES = REAL / "tests/fixtures/pwout"

# the function exactly as it was before the split (reference for equivalence)
OLD_PW_OK = r"""
old_pw_ok() {
  local f="$1"
  [[ -s "${f}" ]] || return 1
  grep -q 'convergence has been achieved' "${f}" || return 1
  grep -q 'JOB DONE' "${f}" || return 1
  if grep -qE 'convergence NOT achieved|Error in routine|%%%%%%%%%%' "${f}"; then
    return 1
  fi
  return 0
}
"""


def verdicts(path: Path) -> dict[str, int]:
    script = OLD_PW_OK + f'''source "{ENV_SH}"
f="$1"
for fn in old_pw_ok lux_pw_ok lux_job_ok lux_converged; do
  "$fn" "$f" && echo "$fn 0" || echo "$fn 1"
done
'''
    out = subprocess.run(["bash", "-c", script, "x", str(path)], capture_output=True, text=True, check=True, env={"PATH": "/usr/bin:/bin"}).stdout
    return {k: int(v) for k, v in (line.split() for line in out.splitlines())}


class PwOutSplit(unittest.TestCase):
    def test_wrapper_equals_old_verdict_on_all_fixtures(self) -> None:
        files = sorted(FIXTURES.rglob("*.pw.out"))
        self.assertGreaterEqual(len(files), 15)
        for f in files:
            v = verdicts(f)
            self.assertEqual(v["lux_pw_ok"], v["old_pw_ok"], f)
            self.assertEqual(v["lux_pw_ok"], 0 if (v["lux_job_ok"] == 0 and v["lux_converged"] == 0) else 1, f)

    def test_halves_report_the_right_reason(self) -> None:
        syn = FIXTURES / "synthetic"
        self.assertEqual({k: v for k, v in verdicts(syn / "conv-no-jobdone.pw.out").items() if k != "old_pw_ok"},
                         {"lux_pw_ok": 1, "lux_job_ok": 1, "lux_converged": 0})
        self.assertEqual(verdicts(syn / "jobdone-no-conv.pw.out")["lux_job_ok"], 0)
        self.assertEqual(verdicts(syn / "jobdone-no-conv.pw.out")["lux_converged"], 1)
        self.assertEqual(verdicts(syn / "conv-with-error-routine.pw.out")["lux_job_ok"], 1)
        self.assertEqual(verdicts(syn / "conv-with-not-achieved.pw.out")["lux_converged"], 1)
        self.assertEqual(verdicts(syn / "empty.pw.out")["lux_job_ok"], 1)

    def test_missing_file_fails_both(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            v = verdicts(Path(td) / "nope.pw.out")
        self.assertEqual((v["lux_pw_ok"], v["lux_job_ok"], v["lux_converged"]), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
