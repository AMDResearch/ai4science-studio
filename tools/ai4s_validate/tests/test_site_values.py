"""A8: lux-qe-env.sh reads the module list, launch env, srun flags and step memory from the rendered site values
(LUX_SITE_VALUES) and keeps its built-in literals when they are absent. Fake `module` and `srun`; no compute."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ai4s_validate import campaign_render as cr
from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
LUX = REAL / "campaigns/w-alloy-lux/deployments-lux"
ENV_SH = LUX / "setup/lux-qe-env.sh"
FAKE_MODULE = '#!/bin/bash\necho "$*" >> "$MODULE_LOG"\n'
FAKE_SRUN = '#!/bin/bash\n{ echo "ARGV $*"; env | sort | sed "s/^/ENV /"; for v in OMP_PLACES OMP_PROC_BIND; do [ -z "${!v+x}" ] || echo "SET $v"; done; } > "$SRUN_LOG"\n'
_DROP = ("OMP_", "SRUN_", "SLURM_", "RANKS_PER", "NPOOL", "UCX_", "OMPI_MCA", "HSA_", "LIBOMPTARGET", "QE_", "BASH_FUNC_", "BASH_ENV",
         "ROCM_MODULE", "AMD_LLVM_MODULE", "OPENMPI_MODULE", "UCX_MODULE", "UCC_MODULE", "LUX_SITE")


class SiteValues(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.addCleanup(self._td.cleanup)
        bindir = self.tmp / "bin"
        bindir.mkdir()
        for name, body in (("module", FAKE_MODULE), ("srun", FAKE_SRUN), ("pw.x", "#!/bin/bash\nexit 0\n")):
            (bindir / name).write_text(body)
            (bindir / name).chmod(0o755)
        self.bindir = bindir
        site, _c = cr.load_layers(REAL / "campaigns/w-alloy-lux/campaign.yaml", REAL)
        self.records = cr.site_launch_records(site)
        self.values = self.tmp / "site-launch.tsv"

    def write(self, records: list[str]) -> str:
        self.values.write_text("".join(r + "\n" for r in records))
        return str(self.values)

    def run_all(self, **extra: str) -> tuple[list[str], str, dict[str, str], list[str], str]:
        for f in ("module.log", "srun.log"):
            (self.tmp / f).unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(_DROP)}
        env.update(PATH=f"{self.bindir}:{env['PATH']}", PW_BIN=str(self.bindir / "pw.x"), MODULE_LOG=str(self.tmp / "module.log"),
                   SRUN_LOG=str(self.tmp / "srun.log"), **extra)
        r = subprocess.run(["bash", "-c", f'source "{ENV_SH}" && lux_load_qe_modules && lux_srun_pw 1 8 pw.in "{self.tmp}/pw.out"'],
                           env=env, check=True, cwd=self.tmp, capture_output=True, text=True)
        lines = (self.tmp / "srun.log").read_text().splitlines()
        argv = next(x for x in lines if x.startswith("ARGV ")).removeprefix("ARGV ")
        senv = dict(x.removeprefix("ENV ").split("=", 1) for x in lines if x.startswith("ENV "))
        still = [x.removeprefix("SET ") for x in lines if x.startswith("SET ")]
        return (self.tmp / "module.log").read_text().splitlines(), argv, senv, still, r.stderr

    LAUNCH_KEYS = ("OMP_NUM_THREADS", "OMP_TARGET_OFFLOAD", "OMPI_MCA_coll_ucc_enable", "UCX_IB_GPU_DIRECT_RDMA",
                   "LIBOMPTARGET_AMDGPU_MAX_ASYNC_COPY_BYTES", "HSA_XNACK")

    def test_site_values_reproduce_the_builtin_literals(self) -> None:
        base = self.run_all()
        site = self.run_all(LUX_SITE_VALUES=self.write(self.records))
        self.assertEqual(base[0], site[0])   # modules, same order
        self.assertEqual(base[1], site[1])   # srun argv
        self.assertEqual([base[2].get(k) for k in self.LAUNCH_KEYS], [site[2].get(k) for k in self.LAUNCH_KEYS])
        self.assertEqual(base[3], site[3])

    def test_values_are_really_read(self) -> None:
        recs = [r for r in self.records if not r.startswith(("module\tQE_MODULE", "srun_flag", "scalar\tsrun_mem", "scalar\tmax_omp", "env\tHSA_XNACK"))]
        recs += ["module\tQE_MODULE\tqe/other", "srun_flag\t--mpi=pmi2", "scalar\tsrun_mem\t4G", "scalar\tmax_omp_threads\t4", "env\tHSA_XNACK\t1"]
        mods, argv, env, _still, _err = self.run_all(LUX_SITE_VALUES=self.write(recs))
        self.assertEqual(mods[-1], "load qe/other")
        self.assertIn("--mem=4G", argv)
        self.assertTrue(argv.split("--cpu-bind=cores")[1].split()[0] == "--mpi=pmi2", argv)
        self.assertIn("-c 4 ", argv)
        self.assertEqual(env["HSA_XNACK"], "1")

    def test_explicit_variables_still_win(self) -> None:
        mods, _argv, env, _s, _e = self.run_all(LUX_SITE_VALUES=self.write(self.records), QE_MODULE="qe/mine", HSA_XNACK="1", QE_UCX_GPU_DIRECT_RDMA="y")
        self.assertEqual(mods[-1], "load qe/mine")
        self.assertEqual((env["HSA_XNACK"], env["UCX_IB_GPU_DIRECT_RDMA"]), ("1", "y"))

    def test_unreadable_file_falls_back_with_a_message(self) -> None:
        base = self.run_all()
        mods, argv, _env, _still, err = self.run_all(LUX_SITE_VALUES=str(self.tmp / "missing.tsv"))
        self.assertEqual((mods, argv), (base[0], base[1]))
        self.assertIn("not readable", err)

    def test_wrappers_render_the_values_next_to_the_logs(self) -> None:
        fb = self.tmp / "fb"
        fb.mkdir()
        (fb / "sbatch").write_text('#!/bin/bash\necho "FAKE $*"\n')
        (fb / "sbatch").chmod(0o755)
        env = {"PATH": f"{fb}:/usr/bin:/bin", "HOME": str(self.tmp), "MATSIM_AGENTS_REPO": str(self.tmp), "KCONV_DIR": str(self.tmp / "kc"),
               "AI4S_PYTHON": sys.executable, "PYTHONPATH": str(REAL / "tools"), "MESHES": "4"}
        dry = subprocess.run([str(LUX / "launchers/submit-qe-kconv-lux.sh")], env=env, capture_output=True, text=True, check=True).stdout
        self.assertIn(f"LUX_SITE_VALUES={self.tmp}/kc/slurm-logs/site-launch.tsv", " ".join(dry.split()).replace("\\,", ","))
        self.assertFalse((self.tmp / "kc").exists())   # a dry run writes nothing
        out = subprocess.run([str(LUX / "launchers/submit-qe-kconv-lux.sh")], env={**env, "SUBMIT": "1"}, capture_output=True, text=True, check=True).stdout
        self.assertIn("LUX_SITE_VALUES=", out)
        self.assertEqual((self.tmp / "kc/slurm-logs/site-launch.tsv").read_text().splitlines(), self.records)

    def test_wrappers_without_python_do_not_mention_site_values(self) -> None:
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.tmp), "MATSIM_AGENTS_REPO": str(self.tmp), "KCONV_DIR": str(self.tmp / "kc")}
        out = subprocess.run([str(LUX / "launchers/submit-qe-kconv-lux.sh")], env=env, capture_output=True, text=True, check=True).stdout
        self.assertNotIn("LUX_SITE_VALUES", out)


if __name__ == "__main__":
    unittest.main()
