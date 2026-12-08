"""w-alloy-lux: one set of QE numerics across the campaign copy, the AL labelling config and the stage control file.

User decision 2026-12-07: ecutwfc 180 / ecutrho 2160 Ry and conv_thr 1e-9 apply to every campaign calculation, AL labelling included. This
pins the three config copies together so one of them cannot drift. 180/2160 is unvalidated on our side (our cutoff study stopped at 160/1920).
Smearing (MV 0.010) and k-point rules are deliberately not asserted here.
"""
from __future__ import annotations

import re
import unittest

import yaml

from ai4s_validate.discover import repo_root_from

CFG = repo_root_from() / "campaigns/w-alloy-lux/config"


class WAlloyCutoffs(unittest.TestCase):
    def test_campaign_copy(self) -> None:
        qe = yaml.safe_load((CFG / "campaign-lux.yaml").read_text())["qe"]
        self.assertEqual((qe["ecutwfc_ry"], qe["ecutrho_ry"], qe["conv_thr_ry"]), (180.0, 2160.0, 1e-9))

    def test_al_labelling_follows(self) -> None:
        text = (CFG / "al.yaml").read_text()
        self.assertRegex(text, r"(?m)^    ecutwfc_ry: 180\.0\s*$")
        self.assertRegex(text, r"(?m)^    ecutrho_ry: 2160\.0\s*$")
        self.assertRegex(text, r"extra_electrons:\s*\{[^}]*conv_thr:\s*1\.0e-0?9")

    def test_stage_control_documents_the_same(self) -> None:
        text = (CFG / "STAGE_EXECUTION_CONTROL.yaml").read_text()
        # Max's compact stage_notes.dft_1024_scf.settings string: "180/2160 Ry, ..., conv_thr 1e-9, ..."
        self.assertRegex(text, r"180/2160 Ry")
        self.assertRegex(text, r"conv_thr 1e-9")

    def test_defect_migration_stage_template(self) -> None:
        text = (CFG.parent / "stages/defect_migration.sh").read_text()
        self.assertIn("ecutwfc_ry: 180.0", text)
        self.assertIn("ecutrho_ry: 2160.0", text)
        self.assertNotRegex(text, re.compile(r"ecut\w+_ry: (100|1200)\.0"))


if __name__ == "__main__":
    unittest.main()
