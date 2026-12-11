"""The AL worker's environment must load the QE binary and torch_scatter against the GCC 14 libstdc++."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
STAGE = ROOT / "campaigns" / "w-alloy-lux" / "stages"
GCC_LIB = "/sw/lux/gcc/14.4.0/lib64"
PW_BIN = Path(os.environ.get("PW_BIN", ROOT.parent / "qe-release-2a3c7844" / "install-gpu" / "bin" / "pw.x"))


def _worker_env() -> dict:
    """The worker's LD_LIBRARY_PATH, built the same way as active_learning_fanout.sh line 130."""
    line = next(l for l in (STAGE / "active_learning_fanout.sh").read_text().splitlines()
                if "LD_LIBRARY_PATH=" in l and GCC_LIB in l)
    assert line.strip().startswith('export LD_LIBRARY_PATH="/sw/lux/gcc/14.4.0/lib64')
    return {**os.environ, "LD_LIBRARY_PATH": GCC_LIB + (":" + os.environ["LD_LIBRARY_PATH"]
                                                        if os.environ.get("LD_LIBRARY_PATH") else "")}


@pytest.mark.skipif(not Path(GCC_LIB, "libstdc++.so.6").is_file(), reason="GCC 14 runtime not on this host")
def test_gcc14_runtime_has_the_symbol_torch_scatter_needs():
    out = subprocess.run(["strings", str(Path(GCC_LIB, "libstdc++.so.6"))], capture_output=True, text=True).stdout
    assert "CXXABI_1.3.15" in out


@pytest.mark.skipif(shutil.which("ldd") is None or not PW_BIN.is_file(), reason="QE binary or ldd not on this host")
def test_pw_x_resolves_libstdcxx_from_the_worker_path():
    out = subprocess.run(["ldd", str(PW_BIN)], capture_output=True, text=True, env=_worker_env()).stdout
    assert "libstdc++.so.6 => " + GCC_LIB in out
    assert "not found" not in out


@pytest.mark.skipif(not Path(os.environ.get("MATSIM_PY", "")).is_file(), reason="MATSIM_PY not set")
def test_torch_scatter_loads_under_the_worker_path():
    code = "import torch_scatter; print('ok')"
    run = subprocess.run([os.environ["MATSIM_PY"], "-c", code], capture_output=True, text=True,
                         env=_worker_env(), timeout=300)
    assert run.returncode == 0, run.stderr[-800:]
    assert "CXXABI_1.3.15" not in run.stderr
