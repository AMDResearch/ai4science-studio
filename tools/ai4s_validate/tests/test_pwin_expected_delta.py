"""S5b expected-delta mechanism (tools/regress/pwin_compare.py): stricter than --ignore, keyed to a pin."""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ai4s_validate.discover import repo_root_from

sys.path.insert(0, str(repo_root_from() / "tools/regress"))
import pwin_compare as pc  # noqa: E402

PIN = "446a375b9817355ad337fdbd35be4ca603659076"
OTHER = "b" * 40
BASE = "&ELECTRONS\n  electron_maxstep = {ms}\n  mixing_beta = 1.0d-01\n/\nK_POINTS automatic\n4 4 4 0 0 0\n"


def tree(root: Path, new_ms: str, extra: str = "") -> tuple[Path, Path, Path]:
    old, kc, full = root / "old", root / "kc", root / "full"
    for k in (4, 6, 8):
        (old / "kconv-lux" / f"k{k}").mkdir(parents=True)
        (old / "kconv-lux" / f"k{k}" / "pw.in").write_text(BASE.format(ms=150))
        (kc / f"k{k}").mkdir(parents=True)
        (kc / f"k{k}" / "pw.in").write_text(BASE.format(ms=new_ms).replace("/\nK_POINTS", extra + "/\nK_POINTS", 1))
    (old / "campaign-inputs" / "c1").mkdir(parents=True)
    (old / "campaign-inputs" / "c1" / "pw.in").write_text(BASE.format(ms=150))
    (full / "c1").mkdir(parents=True)
    (full / "c1" / "pw.in").write_text(BASE.format(ms=new_ms))
    return old, kc, full


def run(root: Path, new_ms: str, pin: str, extra: str = "", delta: str = "electron_maxstep=150:200") -> int:
    f = root / "delta.txt"
    f.write_text(f"pin={PIN}\n{delta}\n")
    old, kc, full = tree(root, new_ms, extra)
    with redirect_stdout(io.StringIO()):
        return pc.against_previous(old, kc, full, frozenset(), pc.load_expected_delta(f, pin))


class ExpectedDelta(unittest.TestCase):
    def go(self, *a, **k) -> int:
        with tempfile.TemporaryDirectory() as td:
            return run(Path(td), *a, **k)

    def test_pass(self) -> None:
        self.assertEqual(self.go("200", PIN), 0)

    def test_wrong_value(self) -> None:
        self.assertEqual(self.go("250", PIN), 1)

    def test_missing_delta(self) -> None:
        self.assertEqual(self.go("150", PIN), 1)

    def test_extra_key(self) -> None:
        self.assertEqual(self.go("200", PIN, extra="  mixing_ndim = 12\n"), 1)

    def test_expires_with_pin(self) -> None:
        self.assertEqual(self.go("200", OTHER), 1)   # delta inert at another pin: any difference fails
        self.assertEqual(self.go("150", OTHER), 0)   # and no difference passes


if __name__ == "__main__":
    unittest.main()
