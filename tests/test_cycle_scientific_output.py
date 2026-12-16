import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from campaign_agents.scientific_output import freeze_cycle


class CycleArchiveTests(unittest.TestCase):
    def test_coordinator_archives_before_proposing_next_cycle(self):
        from campaign_agents import hypotheses

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"hypothesis_id": "H00", "composition": {}, "rationale": "test"}]
            hypotheses.start_cycle(root, 1, rows)
            run = hypotheses.cycle_dir(root, 1) / "H00/run"
            (run / "screened.extxyz").write_text("1\n\nW 0 0 0\n")

            def propose(*args):
                self.assertTrue((hypotheses.cycle_dir(root, 1) / "scientific-output/manifest.json").is_file())
                return rows

            with patch.object(hypotheses, "tick_branches", return_value={"scored": ["H00"]}), \
                    patch.object(hypotheses, "scores", return_value={"H00": {"score": 0.5}}), \
                    patch.object(hypotheses, "propose", side_effect=propose):
                status = hypotheses.advance(root / "campaign.yaml", root,
                    campaign_data={"active_learning": {"max_hypothesis_cycles": 2}},
                    count=1, max_concurrent=1, use_llm=False)
            self.assertEqual(status["opened_cycle"], 2)

    def test_final_driver_status_creates_archive_before_complete(self):
        from campaign_agents import hypotheses

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hypotheses.start_cycle(root, 1, [{"hypothesis_id": "H00", "composition": {}}])
            with patch.object(hypotheses, "scores", return_value={"H00": {"score": None}}):
                self.assertEqual(hypotheses.driver_status(root, 1), "complete")
            self.assertTrue((hypotheses.cycle_dir(root, 1) / "scientific-output/manifest.json").exists())

    def test_files_metrics_rejections_and_checksum_survive_source_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "hypotheses/cycle-001/H00/run"
            run.mkdir(parents=True)
            structure = run / "screened.extxyz"
            structure.write_text('1\nProperties=species:S:1:pos:R:3\nW 0 0 0\n')
            metrics = {"structure_path": str(structure), "accepted": False,
                       "energy_eV": -1.2, "missing_property": None}
            (run / "screening.json").write_text(json.dumps(metrics))
            manifest = freeze_cycle(root, 1, {"H00": {"risk": 0.2}})
            saved = json.loads(manifest.read_text())
            self.assertEqual(len(saved["files"]), 2)
            link = saved["structure_metric_links"][0]
            self.assertFalse(link["figures_of_merit_record"]["accepted"])
            self.assertIsNone(link["figures_of_merit_record"]["missing_property"])
            structure.unlink()
            self.assertTrue((manifest.parent / link["structures"]["structure_path"]).exists())
            self.assertEqual(freeze_cycle(root, 1, {}), manifest)
            (manifest.parent / link["structures"]["structure_path"]).write_text("tampered")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                freeze_cycle(root, 1, {})

    def test_unlinked_branch_scores_are_not_assigned_to_structures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "hypotheses/cycle-001/H00/run"
            run.mkdir(parents=True)
            (run / "result.json").write_text(json.dumps({"structure_path": "absent.extxyz", "score": 5}))
            manifest = json.loads(freeze_cycle(root, 1, {"H00": {"score": 4}}).read_text())
            self.assertEqual(manifest["structure_metric_links"], [])
            self.assertEqual(len(manifest["unresolved_structure_references"]), 1)
            self.assertEqual(manifest["branch_screening_evidence"]["H00"]["score"], 4)