"""S12 guard with a fake squeue."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from ai4s_validate.discover import repo_root_from

SCRIPT = repo_root_from() / "tools/regress/no_inflight.sh"


class NoInflight(unittest.TestCase):
    def run_guard(self, squeue_out: str | None) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as td:
            if squeue_out is not None:
                f = Path(td) / "squeue"
                f.write_text(f"#!/bin/bash\ncat <<'EOF'\n{squeue_out}EOF\n")
                f.chmod(0o755)
            # PATH holds only the fake squeue (if any) and symlinks to the few tools the script needs: the real squeue is hidden
            for tool in ("awk", "sed", "id", "cat"):
                (Path(td) / tool).symlink_to(next(p for p in (f"/usr/bin/{tool}", f"/bin/{tool}") if Path(p).exists()))
            env = {"PATH": td, "USER": "someone"}
            return subprocess.run(["/bin/bash", str(SCRIPT)], env=env, capture_output=True, text=True)

    def test_empty_queue_passes(self) -> None:
        self.assertEqual(self.run_guard("").returncode, 0)

    def test_unrelated_job_passes(self) -> None:
        self.assertEqual(self.run_guard("1 bash RUNNING\n2 train PENDING\n").returncode, 0)

    def test_walloy_and_qe_jobs_fail(self) -> None:
        for name in ("walloy-kconv", "walloy-omp8", "qe-1024"):
            r = self.run_guard(f"123 {name} RUNNING\n")
            self.assertEqual(r.returncode, 1, name)
            self.assertIn(name, r.stderr)

    def test_missing_squeue_is_skipped_loudly(self) -> None:
        r = self.run_guard(None)
        self.assertEqual(r.returncode, 0)
        self.assertIn("squeue not available", r.stdout)


if __name__ == "__main__":
    unittest.main()
