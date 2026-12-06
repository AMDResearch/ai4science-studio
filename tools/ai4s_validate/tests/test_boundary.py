"""Ratchet semantics of the boundary rules (S10) and the reference linter (S11)."""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml

from ai4s_validate.boundary import BASELINE_REL, check_boundary
from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()


class Ratchet(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for d in ("sites", "campaigns", "docs", "tools/ai4s_validate"):
            if (REAL / d).is_dir():
                shutil.copytree(REAL / d, self.tmp / d, ignore=shutil.ignore_patterns("__pycache__"))
        (self.tmp / "material_science").symlink_to(REAL / "material_science")
        self.lux = self.tmp / "campaigns/w-alloy-lux/deployments-lux"

    def codes(self, level: str | None = None, strict: bool = False) -> set[str]:
        return {f.code for f in check_boundary(self.tmp, strict=strict).findings if level in (None, f.level)}

    def test_repo_baseline_is_exact(self) -> None:
        self.assertEqual(check_boundary(REAL, strict=True).errors, [], "baseline out of date: python -m ai4s_validate boundary-baseline")

    def test_known_hits_are_warnings(self) -> None:
        w = self.codes("warning")
        self.assertIn("boundary-scheduler-literal", w)
        self.assertIn("boundary-physics-file", w)
        self.assertEqual(self.codes("error", strict=True), set())

    def test_new_scheduler_literal_fails(self) -> None:
        job = self.lux / "campaigns/qe-1024/qe_1024_job.sbatch"
        job.write_text(job.read_text() + "\n#SBATCH -q debug\n")
        self.assertIn("boundary-new-hit", self.codes("error", strict=True))

    def test_new_physics_key_in_config_fails(self) -> None:
        cfg = self.tmp / "campaigns/w-alloy-lux/config/campaign-lux.yaml"
        data = yaml.safe_load(cfg.read_text())
        data["qe"]["ecutrho_ry"] = 1300.0
        data["extra"] = {"kpoints": [1, 1, 1]}
        cfg.write_text(yaml.safe_dump(data))
        self.assertIn("boundary-new-hit", self.codes("error", strict=True))

    def test_removed_hit_requires_baseline_shrink(self) -> None:
        job = self.lux / "campaigns/qe-1024/qe_1024_job.sbatch"
        job.write_text("\n".join(l for l in job.read_text().splitlines() if not l.startswith("#SBATCH -N")) + "\n")
        self.assertIn("boundary-baseline-stale", self.codes("error", strict=True))

    def test_dead_reference_fails(self) -> None:
        (self.tmp / "docs/x.md").write_text("see campaigns/w-alloy-lux/deployments" + "-lux/setup/nope.sh\n")
        self.assertIn("boundary-new-hit", self.codes("error", strict=True))
        (self.tmp / "docs/x.md").write_text("see campaigns/w-alloy-lux/deployments-lux/setup/lux-qe-env.sh\n")
        self.assertEqual(self.codes("error"), set())

    def test_default_mode_new_hit_is_only_a_warning(self) -> None:
        job = self.lux / "campaigns/qe-1024/qe_1024_job.sbatch"
        job.write_text(job.read_text() + "\n#SBATCH -q debug\n")
        self.assertEqual(self.codes("error"), set())
        self.assertIn("boundary-new-hit", self.codes("warning"))

    def test_env_var_switches_to_strict(self) -> None:
        job = self.lux / "campaigns/qe-1024/qe_1024_job.sbatch"
        job.write_text(job.read_text() + "\n#SBATCH -q debug\n")
        old = os.environ.get("AI4S_BOUNDARY_STRICT")
        os.environ["AI4S_BOUNDARY_STRICT"] = "1"
        try:
            self.assertIn("boundary-new-hit", {f.code for f in check_boundary(self.tmp).errors})
        finally:
            os.environ.pop("AI4S_BOUNDARY_STRICT") if old is None else os.environ.__setitem__("AI4S_BOUNDARY_STRICT", old)

    def test_baseline_file_present(self) -> None:
        self.assertTrue((REAL / BASELINE_REL).is_file())


if __name__ == "__main__":
    unittest.main()
