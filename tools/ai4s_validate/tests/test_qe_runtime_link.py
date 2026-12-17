"""The AL worker's environment must load the QE binary and torch_scatter against the GCC 14 libstdc++."""

import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STAGE = ROOT / "campaigns" / "w-alloy-lux" / "stages"
GCC_LIB = "/sw/lux/gcc/14.4.0/lib64"
PW_BIN = Path(os.environ.get("PW_BIN", ROOT.parent / "qe-release-2a3c7844" / "install-gpu" / "bin" / "pw.x"))


def _worker_env() -> dict:
    """The worker's LD_LIBRARY_PATH, built as active_learning_fanout.sh line 130 does."""
    line = next(l for l in (STAGE / "active_learning_fanout.sh").read_text().splitlines()
                if "LD_LIBRARY_PATH=" in l and GCC_LIB in l)
    assert line.strip().startswith('export LD_LIBRARY_PATH="/sw/lux/gcc/14.4.0/lib64')
    return {**os.environ, "LD_LIBRARY_PATH": GCC_LIB + (":" + os.environ["LD_LIBRARY_PATH"]
                                                        if os.environ.get("LD_LIBRARY_PATH") else "")}


class QeRuntimeLinkTest(unittest.TestCase):
    @unittest.skipUnless(Path(GCC_LIB, "libstdc++.so.6").is_file(), "GCC 14 runtime not on this host")
    def test_gcc14_runtime_has_the_symbol_torch_scatter_needs(self):
        out = subprocess.run(["strings", str(Path(GCC_LIB, "libstdc++.so.6"))],
                             capture_output=True, text=True).stdout
        self.assertIn("CXXABI_1.3.15", out)

    @unittest.skipUnless(shutil.which("ldd") and PW_BIN.is_file(), "QE binary or ldd not on this host")
    def test_pw_x_resolves_libstdcxx_from_the_worker_path(self):
        out = subprocess.run(["ldd", str(PW_BIN)], capture_output=True, text=True, env=_worker_env()).stdout
        self.assertIn("libstdc++.so.6 => " + GCC_LIB, out)
        self.assertNotIn("not found", out)

    def test_torch_scatter_loads_under_the_worker_path(self):
        py = os.environ.get("MATSIM_PY", sys.executable)
        run = subprocess.run([py, "-c", "import torch_scatter; print('ok')"], capture_output=True,
                             text=True, env=_worker_env(), timeout=300)
        if "No module named 'torch_scatter'" in run.stderr:
            self.skipTest("torch_scatter not installed in this interpreter")
        self.assertEqual(run.returncode, 0, run.stderr[-800:])
        self.assertNotIn("CXXABI_1.3.15", run.stderr)


if __name__ == "__main__":
    unittest.main()
