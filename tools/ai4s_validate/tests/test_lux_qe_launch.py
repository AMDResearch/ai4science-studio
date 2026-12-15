"""lux_srun_pw builds the validated launch command (fake srun: proves command construction only, not performance)."""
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

FAKE_SRUN = """#!/bin/bash
echo "ARGS: $*"
echo "OMP_NUM_THREADS=${OMP_NUM_THREADS-<unset>} OMP_PLACES=${OMP_PLACES-<unset>} OMP_PROC_BIND=${OMP_PROC_BIND-<unset>}"
echo "UCC=${OMPI_MCA_coll_ucc_enable-<unset>} RDMA=${UCX_IB_GPU_DIRECT_RDMA-<unset>}"
"""


class _Fake(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.addCleanup(self._td.cleanup)
        bindir = self.tmp / "bin"
        bindir.mkdir()
        for name, body in (("srun", FAKE_SRUN), ("module", "#!/bin/bash\nexit 0\n"), ("pw.x", "#!/bin/bash\nexit 0\n")):
            f = bindir / name
            f.write_text(body)
            f.chmod(0o755)
        self.bindir = bindir

    def env(self, **extra: str) -> dict[str, str]:
        e = {k: v for k, v in os.environ.items()
             # Drop BASH_ENV and exported BASH_FUNC_* shell functions. On a Lux login node BASH_ENV sources Lmod into every
             # non-interactive bash, which defines a real `module` function that shadows the fake `module` on PATH, so each
             # job-script test ran real `module load` x6 (about 2 min of the ~2.5 min suite; now ~25 s).
             if not k.startswith(("OMP_", "SRUN_", "SLURM_", "RANKS_PER", "NPOOL", "UCX_", "OMPI_MCA", "BASH_FUNC_", "BASH_ENV"))}
        e["PATH"] = f"{self.bindir}:{e['PATH']}"
        e["PW_BIN"] = str(self.bindir / "pw.x")
        e.update(extra)
        return e


class SrunCommand(_Fake):
    def run_pw(self, **extra: str) -> str:
        out = self.tmp / "pw.out"
        script = f'source "{ENV_SH}"; lux_srun_pw 2 4 pw.in "{out}"'
        # OMP_PLACES / OMP_PROC_BIND set by the caller must be removed by the launcher.
        subprocess.run(["bash", "-c", script], env=self.env(**extra), check=True, cwd=self.tmp)
        return out.read_text()

    def check(self, text: str, threads: int, bind: str) -> None:
        self.assertIn(f"-c {threads} ", text)
        self.assertIn(f"--cpu-bind={bind}", text)
        self.assertIn("--ntasks-per-node=8", text)
        self.assertIn("--mem=0", text)
        self.assertIn("--mpi=pmix", text)
        self.assertIn("-npool 4", text)
        self.assertIn(f"OMP_NUM_THREADS={threads} OMP_PLACES=<unset> OMP_PROC_BIND=<unset>", text)
        self.assertIn("UCC=0 RDMA=no", text)

    def test_unset_defaults_to_16_with_core_binding(self) -> None:
        self.check(self.run_pw(), 16, "cores")

    def test_one_thread_uses_no_binding(self) -> None:
        self.check(self.run_pw(OMP_NUM_THREADS="1"), 1, "none")

    def test_eight_threads(self) -> None:
        self.check(self.run_pw(OMP_NUM_THREADS="8"), 8, "cores")

    def test_sixteen_threads(self) -> None:
        self.check(self.run_pw(OMP_NUM_THREADS="16"), 16, "cores")

    def test_omp_places_and_bind_are_unset_even_if_caller_sets_them(self) -> None:
        self.check(self.run_pw(OMP_NUM_THREADS="8", OMP_PLACES="cores", OMP_PROC_BIND="close"), 8, "cores")

    def test_explicit_srun_cpu_bind_wins(self) -> None:
        self.check(self.run_pw(OMP_NUM_THREADS="8", SRUN_CPU_BIND="none"), 8, "none")

    def test_default_follows_ranks_per_node_and_cap(self) -> None:
        text = self.run_pw(RANKS_PER_NODE="4")  # 128/4 = 32, capped at 16
        self.assertIn("-c 16 ", text)
        text = self.run_pw(RANKS_PER_NODE="16")  # 128/16 = 8
        self.assertIn("-c 8 ", text)
        self.assertIn("--ntasks-per-node=16", text)
        text = self.run_pw(RANKS_PER_NODE="8", SLURM_CPUS_ON_NODE="64")  # 64/8 = 8
        self.assertIn("-c 8 ", text)


class Npool1024(_Fake):
    def run_job(self, **extra: str) -> subprocess.CompletedProcess[str]:
        calc = self.tmp / "calc"
        calc.mkdir(exist_ok=True)
        (calc / "pw.in").write_text("&system\n nat = 1024\n/\nK_POINTS automatic\n3 3 3 0 0 0\n")
        e = self.env(PROJECT_ROOT=str(self.tmp), LUX_DIR=str(LUX), CALC_DIR=str(calc), **extra)
        return subprocess.run(["bash", str(JOB_1024)], env=e, capture_output=True, text=True, cwd=self.tmp)

    def test_checkpoint_is_off_by_default(self) -> None:
        # QE_CHECKPOINT unset: one plain lux_srun_pw launch, no engine python needed, no segment driver
        r = self.run_job(SLURM_JOB_NUM_NODES="8", MATSIM_PY="/nonexistent/python")
        self.assertNotIn("REFUSED", r.stderr)
        self.assertTrue((self.tmp / "calc" / "pw.out").exists())

    def test_default_on_8_nodes_is_npool_4(self) -> None:
        r = self.run_job(SLURM_JOB_NUM_NODES="8")
        self.assertIn("npool=4 ", r.stdout)
        self.assertIn("-npool 4", (self.tmp / "calc" / "pw.out").read_text())

    def test_default_on_16_nodes_is_npool_4(self) -> None:
        # the owner's 1,024-atom rule (2026-12-08, Max): 16 nodes, 128 ranks, 4 pools of 4 nodes
        r = self.run_job(SLURM_JOB_NUM_NODES="16")
        self.assertIn("npool=4 ", r.stdout)
        self.assertIn("-npool 4", (self.tmp / "calc" / "pw.out").read_text())

    def test_other_node_counts_require_explicit_npool(self) -> None:
        for n in ("1", "4", "12"):
            r = self.run_job(SLURM_JOB_NUM_NODES=n)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("NPOOL must be set explicitly", r.stderr)
            self.assertFalse((self.tmp / "calc" / "pw.out").exists())

    def test_explicit_npool_wins(self) -> None:
        r = self.run_job(SLURM_JOB_NUM_NODES="4", NPOOL="2")
        self.assertIn("npool=2 ", r.stdout)

    def test_checkpoint_mode_needs_the_engine_python(self) -> None:
        r = self.run_job(SLURM_JOB_NUM_NODES="8", QE_CHECKPOINT="1", MATSIM_PY="/nonexistent/python")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("needs the engine python", r.stderr)
        self.assertFalse((self.tmp / "calc" / "pw.out").exists())


class SegmentLaunch(_Fake):
    """The checkpoint driver launches each segment through qe_segment_launch.sh -> lux_srun_pw (this repo's launch stack)."""

    SEG = LUX / "campaigns" / "qe-1024" / "qe_segment_launch.sh"

    def test_output_dash_leaves_pw_output_on_stdout(self) -> None:
        r = subprocess.run(["bash", "-c", f'source "{ENV_SH}"; lux_srun_pw 2 4 pw.in -'], env=self.env(),
                           capture_output=True, text=True, cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("-npool 4", r.stdout)
        self.assertIn("lux-gpu-bind.sh", r.stdout)
        self.assertEqual(list(self.tmp.glob("*.err")), [])  # nothing redirected to a file

    def test_segment_launch_runs_the_same_srun_shape(self) -> None:
        r = subprocess.run(["bash", str(self.SEG), "2", "4", "pw.in"], env=self.env(LUX_DIR=str(LUX)),
                           capture_output=True, text=True, cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stderr)
        for want in ("--ntasks-per-node=8", "--cpu-bind=cores", "-npool 4", "--mpi=pmix"):
            self.assertIn(want, r.stdout)


class JobSizeGuard(_Fake):
    """lux_srun_pw refuses the fixed 1-node shape for a cell above 128 atoms before srun (a job submitted by hand past the wrappers)."""

    def run_pw(self, nodes: int, nat: int) -> subprocess.CompletedProcess:
        (self.tmp / "pw.in").write_text(f"&system\n nat = {nat}\n/\n")
        return subprocess.run(["bash", "-c", f'source "{ENV_SH}"; lux_srun_pw {nodes} 8 pw.in "{self.tmp}/pw.out"; echo "rc=$?"'],
                              env=self.env(), capture_output=True, text=True, cwd=self.tmp)

    def test_one_node_above_128_atoms_is_refused_without_calling_srun(self) -> None:
        for nat in (250, 432):
            r = self.run_pw(1, nat)
            self.assertIn("rc=7", r.stdout)
            self.assertIn("REFUSED", r.stderr)
            self.assertIn("494 GB", r.stderr)
            self.assertIn("open_buffer", r.stderr)
            self.assertFalse((self.tmp / "pw.out").exists(), "srun must not have been called")

    def test_54_128_and_multi_node_cells_launch(self) -> None:
        for nodes, nat in ((1, 54), (1, 128), (4, 250), (16, 1024)):
            r = self.run_pw(nodes, nat)
            self.assertIn("rc=0", r.stdout, (nodes, nat, r.stderr))
            self.assertIn(f"-N {nodes}", (self.tmp / "pw.out").read_text())


if __name__ == "__main__":
    unittest.main()
