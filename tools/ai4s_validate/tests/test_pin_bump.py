"""pin_bump_check.sh refuses bad input before doing any work (the full run is a login-CPU job: see docs/campaign-layering.md)."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from ai4s_validate.discover import repo_root_from

SCRIPT = repo_root_from() / "tools/hpc/pin_bump_check.sh"
SHA = "a" * 40


def run(*args: str, repo: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in ("MATSIM_AGENTS_REPO", "MATSIM_PY", "BASH_ENV")}
    if repo:
        env["MATSIM_AGENTS_REPO"] = repo
    return subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True)


class PinBump(unittest.TestCase):
    def test_short_sha_rejected(self) -> None:
        r = run("501f117")
        self.assertEqual(r.returncode, 2)
        self.assertIn("40-char", r.stderr)

    def test_needs_checkout(self) -> None:
        self.assertNotEqual(run(SHA).returncode, 0)

    def test_checkout_must_be_at_new_sha(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["git", "init", "-q", td], check=True)
            subprocess.run(["git", "-C", td, "-c", "user.email=a@b", "-c", "user.name=x", "commit", "-q", "--allow-empty", "-m", "x"], check=True)
            r = run(SHA, repo=td)
            self.assertEqual(r.returncode, 3, r.stderr)
            self.assertIn("not <new-sha>", r.stderr)


if __name__ == "__main__":
    unittest.main()
