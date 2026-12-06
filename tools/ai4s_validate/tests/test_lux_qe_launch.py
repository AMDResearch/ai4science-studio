"""lux_srun_pw hands pw.x to the engine's Lux launcher (fake launcher: proves command construction only, not performance).

w-alloy-lux is pinned to ORNL/matsim-agents 565fed5f, whose deployments/lux/launchers/run-pw-gpu-lux.sh loads the
toolchain, binds one rank per GPU and takes k-point pools as `-nk`. The Studio side only locates that launcher, checks
the allocation, and chooses the pool count for the 1,024-atom SCF (qe_1024_job.sbatch: default nodes/4, lowered to a
divisor of the rank count).
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
LUX = REAL / "campaigns" / "w-alloy-lux" / "deployments-lux"
ENV_SH = LUX / "setup" / "lux-qe-env.sh"
JOB_1024 = LUX / "campaigns" / "qe-1024" / "qe_1024_job.sbatch"

FAKE_LAUNCHER = """#!/bin/bash
echo "LAUNCHER ARGS: $*"
echo "GPUS_PER_NODE=${GPUS_PER_NODE-<unset>} PW_BIN=${PW_BIN-<unset>} PYTHONPATH=${PYTHONPATH-<unset>}"
echo "     convergence has been achieved in  12 iterations"
echo "JOB DONE."
"""


class _Fake(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.addCleanup(self._td.cleanup)
        launchers = self.tmp / "engine" / "deployments" / "lux" / "launchers"
        launchers.mkdir(parents=True)
        self.launcher = launchers / "run-pw-gpu-lux.sh"
        self.launcher.write_text(FAKE_LAUNCHER)
        self.launcher.chmod(0o755)
        self.pw = self.tmp / "pw.x"
        self.pw.write_text("#!/bin/bash\nexit 0\n")
        self.pw.chmod(0o755)

    def env(self, **extra: str) -> dict[str, str]:
        e = {k: v for k, v in os.environ.items()
             if not k.startswith(("OMP_", "SLURM_", "GPUS_PER", "NPOOL", "LUX_QE", "PW_BIN", "QE_PREFIX"))}
        e["PROJECT_ROOT"] = str(self.tmp / "engine")
        e["PW_BIN"] = str(self.pw)
        e["PYTHONPATH"] = "/must/not/reach/pw.x"
        e.update(extra)
        return e


class SrunCommand(_Fake):
    def run_pw(self, nodes: str = "2", npool: str = "4", **extra: str) -> subprocess.CompletedProcess[str]:
        out = self.tmp / "pw.out"
        script = (f'source "{ENV_SH}"; lux_load_qe_modules || exit $?; lux_resolve_pw_bin || exit $?; '
                  f'lux_srun_pw {nodes} {npool} pw.in "{out}" -ndiag 1')
        return subprocess.run(["bash", "-c", script], env=self.env(**extra), capture_output=True, text=True,
                              cwd=self.tmp)

    def test_uses_the_engine_launcher_with_pools_as_nk(self) -> None:
        r = self.run_pw(SLURM_JOB_NUM_NODES="2")
        self.assertEqual(r.returncode, 0, r.stderr)
        text = (self.tmp / "pw.out").read_text()
        self.assertIn("LAUNCHER ARGS: pw.in -nk 4 -ndiag 1", text)
        self.assertIn(f"GPUS_PER_NODE=8 PW_BIN={self.pw} PYTHONPATH=<unset>", text)

    def test_gpus_per_node_is_passed_through(self) -> None:
        self.run_pw(SLURM_JOB_NUM_NODES="2", GPUS_PER_NODE="4")
        self.assertIn("GPUS_PER_NODE=4 ", (self.tmp / "pw.out").read_text())

    def test_node_count_must_match_the_allocation(self) -> None:
        r = self.run_pw(nodes="2", SLURM_JOB_NUM_NODES="4")
        self.assertEqual(r.returncode, 2)
        self.assertIn("uses the whole allocation", r.stderr)
        self.assertFalse((self.tmp / "pw.out").exists())

    def test_missing_launcher_is_refused(self) -> None:
        self.launcher.unlink()
        r = self.run_pw(SLURM_JOB_NUM_NODES="2")
        self.assertEqual(r.returncode, 2)
        self.assertIn("Lux QE launcher not found", r.stderr)

    def test_explicit_launcher_wins(self) -> None:
        other = self.tmp / "other-launcher.sh"
        other.write_text('#!/bin/bash\necho "OTHER $*"\n')
        other.chmod(0o755)
        self.run_pw(SLURM_JOB_NUM_NODES="2", LUX_QE_LAUNCHER=str(other))
        self.assertIn("OTHER pw.in -nk 4", (self.tmp / "pw.out").read_text())

    def test_missing_pw_is_refused(self) -> None:
        r = self.run_pw(SLURM_JOB_NUM_NODES="2", PW_BIN=str(self.tmp / "absent" / "pw.x"))
        self.assertEqual(r.returncode, 2)
        self.assertIn("pw.x not found", r.stderr)


class Npool1024(_Fake):
    def run_job(self, **extra: str) -> subprocess.CompletedProcess[str]:
        calc = self.tmp / "calc"
        calc.mkdir(exist_ok=True)
        (calc / "pw.in").write_text("&system\n nat = 1024\n/\nK_POINTS automatic\n3 3 3 0 0 0\n")
        e = self.env(LUX_DIR=str(LUX), CALC_DIR=str(calc), **extra)
        return subprocess.run(["bash", str(JOB_1024)], env=e, capture_output=True, text=True, cwd=self.tmp)

    def test_default_on_8_nodes_is_two_pools_of_four_nodes(self) -> None:
        r = self.run_job(SLURM_JOB_NUM_NODES="8", QE_CHECKPOINT="0")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("npool=2 ", r.stdout)
        self.assertIn("LAUNCHER ARGS: pw.in -nk 2", (self.tmp / "calc" / "pw.out").read_text())

    def test_checkpoint_mode_without_engine_python_is_refused(self) -> None:
        # Checkpoint segments are the default; they need the engine python (qe_segments.py), never a silent plain run.
        r = self.run_job(SLURM_JOB_NUM_NODES="8", MATSIM_PY=str(self.tmp / "absent" / "python"))
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("checkpoint mode needs the engine python", r.stderr)
        self.assertFalse((self.tmp / "calc" / "pw.out").exists())

    def test_default_is_lowered_to_a_divisor_of_the_ranks(self) -> None:
        for nodes, npool in (("1", "1"), ("4", "1"), ("14", "2"), ("16", "4")):
            r = self.run_job(SLURM_JOB_NUM_NODES=nodes)
            self.assertIn(f"npool={npool} ", r.stdout, (nodes, r.stderr))

    def test_explicit_npool_wins(self) -> None:
        r = self.run_job(SLURM_JOB_NUM_NODES="4", NPOOL="8")
        self.assertIn("npool=8 ", r.stdout)

    def test_npool_that_does_not_divide_the_ranks_is_refused(self) -> None:
        r = self.run_job(SLURM_JOB_NUM_NODES="4", NPOOL="3")
        self.assertEqual(r.returncode, 2)
        self.assertIn("does not divide the 32 MPI ranks", r.stderr)
        self.assertFalse((self.tmp / "calc" / "pw.out").exists())

    def test_small_cell_is_refused(self) -> None:
        calc = self.tmp / "calc"
        calc.mkdir()
        (calc / "pw.in").write_text("&system\n nat = 128\n/\nK_POINTS automatic\n3 3 3 0 0 0\n")
        r = subprocess.run(["bash", str(JOB_1024)], env=self.env(LUX_DIR=str(LUX), CALC_DIR=str(calc),
                           SLURM_JOB_NUM_NODES="8"), capture_output=True, text=True, cwd=self.tmp)
        self.assertEqual(r.returncode, 3)


if __name__ == "__main__":
    unittest.main()
