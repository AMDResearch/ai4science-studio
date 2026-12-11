"""Dry-run tests for the W-alloy stage helper (no apptainer, no engine needed)."""
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
COMMON = REPO / "campaigns" / "w-alloy-lux" / "stages" / "_common.sh"


class ContainerModeTest(unittest.TestCase):
    def run_common(self, extra_env):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            engine = td / "engine"
            (engine / "src").mkdir(parents=True)
            fake = td / "bin"
            fake.mkdir()
            apptainer = fake / "apptainer"
            apptainer.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n')
            apptainer.chmod(apptainer.stat().st_mode | stat.S_IXUSR)
            env = {
                "PATH": f"{fake}:{os.environ['PATH']}",
                "TMPDIR": str(td),
                "MATSIM_AGENTS_REPO": str(engine),
                "OUTPUT_DIR": str(td / "out"),
                **extra_env,
            }
            script = f'source "{COMMON}"; "$MATSIM_PY" -c "print(1)"'
            res = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
            return res, engine

    def test_container_mode_builds_apptainer_exec(self):
        res, engine = self.run_common(
            {"MATSIM_CONTAINER": "1", "MATSIM_SIF": "/img/x.sif", "MATSIM_CONTAINER_OVERLAY": "/ov/o.img"}
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = res.stdout.splitlines()
        self.assertEqual(lines[0], "exec")
        self.assertNotIn("--rocm", lines)  # login node: no GPU flag unless MATSIM_CONTAINER_ROCM=1
        self.assertIn("/ov/o.img:ro", lines)
        self.assertIn(f"PYTHONPATH={engine}/src:/opt/matsim-pkgs", lines)
        self.assertEqual(lines[-3:], ["python3", "-c", "print(1)"])
        self.assertIn("/img/x.sif", lines)

    def test_rocm_flag_only_when_requested(self):
        res, _ = self.run_common(
            {"MATSIM_CONTAINER": "1", "MATSIM_SIF": "/img/x.sif", "MATSIM_CONTAINER_ROCM": "1"}
        )
        self.assertIn("--rocm", res.stdout.splitlines())

    def test_container_env_and_multi_path_pypath(self):
        res, engine = self.run_common(
            {
                "MATSIM_CONTAINER": "1",
                "MATSIM_SIF": "/img/x.sif",
                "MATSIM_CONTAINER_PYPATH": "/opt/matsim-pkgs:/opt/hydragnn-pkgs:/opt/hydragnn-src",
                "MATSIM_CONTAINER_ENV": "MPI4PY_LIBMPI=/opt/hydragnn-mpich/lib/libmpi.so.12",
            }
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = res.stdout.splitlines()
        self.assertIn("MPI4PY_LIBMPI=/opt/hydragnn-mpich/lib/libmpi.so.12", lines)
        self.assertIn(f"PYTHONPATH={engine}/src:/opt/matsim-pkgs:/opt/hydragnn-pkgs:/opt/hydragnn-src", lines)

    def test_no_container_env_flag_by_default(self):
        res, _ = self.run_common({"MATSIM_CONTAINER": "1", "MATSIM_SIF": "/img/x.sif"})
        self.assertEqual(sum(1 for line in res.stdout.splitlines() if line == "--env"), 1)  # only PYTHONPATH

    def test_container_mode_requires_sif(self):
        res, _ = self.run_common({"MATSIM_CONTAINER": "1"})
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("MATSIM_SIF", res.stderr)

    def test_host_python_mode_still_needs_matsim_py(self):
        res, _ = self.run_common({})
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("MATSIM_PY", res.stderr)


if __name__ == "__main__":
    unittest.main()
