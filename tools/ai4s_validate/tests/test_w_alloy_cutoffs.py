"""w-alloy-lux: one set of QE numerics across the engine campaign file, the prepare overlay, the AL labelling config and the stage control file.

User decision 2026-12-07: ecutwfc 180 / ecutrho 2160 Ry and conv_thr 1e-9 apply to every campaign calculation, AL labelling included. This
pins the numerics together so one of them cannot drift (the deployment copy campaign-lux.yaml was deleted 2026-12-08: the engine's own file
at the pin carries 180/2160, the conv_thr override is the launcher overlay). 180/2160 is unvalidated on our side (our cutoff study stopped at 160/1920).
Smearing (MV 0.010) and k-point rules are deliberately not asserted here.
"""
from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

import yaml

from ai4s_validate.discover import repo_root_from

CFG = repo_root_from() / "campaigns/w-alloy-lux/config"


class WAlloyCutoffs(unittest.TestCase):
    def test_prepare_overlay_default_conv_thr(self) -> None:
        text = (CFG.parent / "deployments-lux/launchers/prepare-walloy-lux.sh").read_text()
        self.assertIn('add_set qe.conv_thr_ry "${AI4S_QE_CONV_THR_RY:-1.0e-9}"', text)
        self.assertFalse((CFG / "campaign-lux.yaml").exists(), "the deployment copy was deleted; the engine file plus the overlay replace it")

    @unittest.skipUnless(os.environ.get("MATSIM_AGENTS_REPO"), "MATSIM_AGENTS_REPO not set: the engine campaign file is not checked")
    def test_engine_file_cutoffs_at_the_pin(self) -> None:
        eng = yaml.safe_load((CFG.parent / "campaign.yaml").read_text())["engine"]
        qe = yaml.safe_load(Path(os.environ["MATSIM_AGENTS_REPO"], eng["workflow_config"]).read_text())["qe"]
        self.assertEqual((qe["ecutwfc_ry"], qe["ecutrho_ry"]), (180.0, 2160.0))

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
