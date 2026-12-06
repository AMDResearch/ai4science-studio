"""S13 comparer judges pw.out text (no compute)."""
from __future__ import annotations

import sys
import unittest

from ai4s_validate.discover import repo_root_from

sys.path.insert(0, str(repo_root_from() / "tools/regress"))
import smoke_compare as sc  # noqa: E402

GOOD = ("     Number of MPI processes:                 8\n     K-points division:     npool     =       8\n"
        "     total energy              =  -82706.03697355 Ry\n     estimated scf accuracy    <      10.51725861 Ry\n     JOB DONE.\n")


class Smoke(unittest.TestCase):
    def ok(self, new: str, err: str = "") -> bool:
        return all(o for _, o, _ in sc.judge(new, GOOD, err))

    def test_pass(self) -> None:
        self.assertTrue(self.ok(GOOD))

    def test_energy_off(self) -> None:
        self.assertFalse(self.ok(GOOD.replace("82706.03697355", "82706.03797355")))

    def test_no_jobdone(self) -> None:
        self.assertFalse(self.ok(GOOD.replace("JOB DONE.", "")))

    def test_npool(self) -> None:
        self.assertFalse(self.ok(GOOD.replace("=       8\n     total", "=       1\n     total")))

    def test_ucx(self) -> None:
        self.assertFalse(self.ok(GOOD, "UCX ERROR ibv_reg_mr"))


if __name__ == "__main__":
    unittest.main()
