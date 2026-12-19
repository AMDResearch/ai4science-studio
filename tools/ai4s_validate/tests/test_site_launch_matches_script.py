"""A2: the Lux launch facts declared in sites/lux.yaml equal what lux-qe-env.sh actually loads/exports/passes to srun.

The site YAML is a COPY (nothing reads it yet); this test is what keeps the copy honest until a consumer exists.
Fake `module` and `srun` on PATH: proves command construction only, not run-time behaviour.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

from ai4s_validate.discover import repo_root_from

REAL = repo_root_from()
ENV_SH = REAL / "campaigns/w-alloy-lux/deployments-lux/setup/lux-qe-env.sh"
SITE = yaml.safe_load((REAL / "sites/lux.yaml").read_text())

FAKE_MODULE = '#!/bin/bash\necho "$*" >> "$MODULE_LOG"\n'
FAKE_SRUN = '#!/bin/bash\n{ echo "ARGV $*"; env | sort | sed "s/^/ENV /"; for v in OMP_PLACES OMP_PROC_BIND; do [ -z "${!v+x}" ] || echo "SET $v"; done; } > "$SRUN_LOG"\n'

# env prefixes a caller may legitimately have set that would change the defaults under test
_DROP = ("OMP_", "SRUN_", "SLURM_", "RANKS_PER", "NPOOL", "UCX_", "OMPI_MCA", "HSA_", "LIBOMPTARGET", "QE_", "BASH_FUNC_", "BASH_ENV",
         "ROCM_MODULE", "AMD_LLVM_MODULE", "OPENMPI_MODULE", "UCX_MODULE", "UCC_MODULE")


class SiteMatchesScript(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.addCleanup(self._td.cleanup)
        bindir = self.tmp / "bin"
        bindir.mkdir()
        for name, body in (("module", FAKE_MODULE), ("srun", FAKE_SRUN), ("pw.x", "#!/bin/bash\nexit 0\n")):
            f = bindir / name
            f.write_text(body)
            f.chmod(0o755)
        self.bindir = bindir
        self.module_log = self.tmp / "module.log"
        self.srun_log = self.tmp / "srun.log"

    def run_script(self, body: str, **extra: str) -> None:
        env = {k: v for k, v in os.environ.items() if not k.startswith(_DROP)}
        env.update(PATH=f"{self.bindir}:{env['PATH']}", PW_BIN=str(self.bindir / "pw.x"),
                   MODULE_LOG=str(self.module_log), SRUN_LOG=str(self.srun_log), **extra)
        subprocess.run(["bash", "-c", f'source "{ENV_SH}"; {body}'], env=env, check=True, cwd=self.tmp)

    def srun(self, **extra: str) -> tuple[str, dict[str, str], list[str]]:
        self.run_script(f'lux_srun_pw 1 8 pw.in "{self.tmp}/pw.out"', **extra)
        lines = self.srun_log.read_text().splitlines()
        argv = next(line for line in lines if line.startswith("ARGV ")).removeprefix("ARGV ")
        env = dict(line.removeprefix("ENV ").split("=", 1) for line in lines if line.startswith("ENV "))
        return argv, env, [line.removeprefix("SET ") for line in lines if line.startswith("SET ")]

    def test_modules_equal_the_loaded_modules_in_order(self) -> None:
        self.run_script("lux_load_qe_modules")
        loaded = [line.removeprefix("load ") for line in self.module_log.read_text().splitlines()]
        self.assertEqual(loaded, [m["default"] for m in SITE["modules"]])

    def test_module_override_variables_are_the_ones_the_script_honours(self) -> None:
        self.run_script("lux_load_qe_modules", **{m["env"]: f"x/{i}" for i, m in enumerate(SITE["modules"])})
        loaded = [line.removeprefix("load ") for line in self.module_log.read_text().splitlines()]
        self.assertEqual(loaded, [f"x/{i}" for i in range(len(SITE["modules"]))])

    def test_launch_env_equals_the_exports(self) -> None:
        _argv, env, _ = self.srun()
        for name, value in SITE["launch"]["env"].items():
            self.assertEqual(env.get(name), value, name)

    def test_unset_variables_are_unset_even_when_the_caller_sets_them(self) -> None:
        _argv, env, still_set = self.srun(OMP_PLACES="cores", OMP_PROC_BIND="close")
        self.assertEqual(still_set, [])
        for name in SITE["launch"]["unset"]:
            self.assertNotIn(name, env)

    def test_srun_flags_memory_ranks_and_threads(self) -> None:
        argv, env, _ = self.srun()
        launch = SITE["launch"]
        for flag in launch["srun_flags"]:
            self.assertIn(f" {flag} ", f" {argv} ")
        self.assertIn(f"--mem={SITE['memory']['srun_mem']} ", argv)
        self.assertIn(f"--ntasks-per-node={launch['ranks_per_node']} ", argv)
        threads = min(SITE["node_geometry"]["cores_per_node"] // launch["ranks_per_node"], launch["max_omp_threads"])
        self.assertEqual(env["OMP_NUM_THREADS"], str(threads))
        self.assertIn(f"-c {threads} ", argv)
        self.assertIn(f"--cpu-bind={launch['cpu_bind']['multi_thread']} ", argv)

    def test_thread_cap_and_single_thread_binding(self) -> None:
        launch = SITE["launch"]
        _a, env, _ = self.srun(SLURM_CPUS_ON_NODE="1024")  # more cores than the cap allows
        self.assertEqual(env["OMP_NUM_THREADS"], str(launch["max_omp_threads"]))
        argv, env, _ = self.srun(OMP_NUM_THREADS="1")
        self.assertIn(f"--cpu-bind={launch['cpu_bind']['single_thread']} ", argv)

    def test_site_copy_has_no_physics_or_account(self) -> None:
        # check_site already rejects these at `make check`; assert the new blocks stay clean of them too
        text = yaml.safe_dump({k: SITE[k] for k in ("modules", "launch", "memory")})
        for word in ("ecutwfc", "kpts", "conv_thr", "ven136", "csc709", "lrn130"):
            self.assertNotIn(word, text)


if __name__ == "__main__":
    unittest.main()
