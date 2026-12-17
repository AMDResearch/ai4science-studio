import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from campaign_agents.scientific_output import freeze_cycle


class CycleArchiveTests(unittest.TestCase):
    def test_late_evidence_logs_registry_and_comparison_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "hypotheses/cycle-001/H00/run"
            (run / "logs").mkdir(parents=True)
            (run / "agents").mkdir()
            (run / "logs/physics.log").write_text("energy=1 api_key=do-not-export\n")
            (run / "agents/events.jsonl").write_text('{"event":"failed"}\n')
            (run / "agents/environment.json").write_text('{"password":"excluded"}')
            (root / "agents").mkdir()
            (root / "agents/jobs.json").write_text('{"job_count":2,"token":"hidden"}')
            (root / "agents/environment.json").write_text('{"private":"excluded"}')
            (run / "first.pk").write_bytes(b"checkpoint")
            (run / "second.pk").write_bytes(b"checkpoint")
            attempt = run / "dft_attempts/attempt-0001/frame"
            attempt.mkdir(parents=True)
            (attempt / "pw.out").write_text("converged")
            (attempt / "wavefunction.wfc").write_text("scratch")
            first = freeze_cycle(root, 1, {"H00": {"score": 1}})
            manifest = json.loads(first.read_text())
            campaign = next(row for row in manifest["files"] if row["branch"] is None)
            self.assertEqual(campaign["source_path"], "agents/jobs.json")
            self.assertNotIn("hidden", (first.parent / campaign["archive_path"]).read_text())
            log = next(
                row
                for row in manifest["files"]
                if row["source_path"] == "logs/physics.log"
            )
            self.assertNotIn(
                "do-not-export", (first.parent / log["archive_path"]).read_text()
            )
            model_rows = [
                row for row in manifest["files"] if row["source_path"].endswith(".pk")
            ]
            self.assertEqual(
                model_rows[0]["registry_path"], model_rows[1]["registry_path"]
            )
            self.assertTrue((root / model_rows[0]["registry_path"]).is_file())
            sources = {row["source_path"] for row in manifest["files"]}
            self.assertIn("agents/events.jsonl", sources)
            self.assertNotIn("agents/environment.json", sources)
            self.assertNotIn(
                "dft_attempts/attempt-0001/frame/wavefunction.wfc", sources
            )
            original = first.read_bytes()
            (run / "late.json").write_text(
                json.dumps({"stress_GPa": 0.2, "uncertainty": None})
            )
            second = freeze_cycle(root, 1, {"H00": {"score": 1}})
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), original)
            self.assertEqual(freeze_cycle(root, 1, {"H00": {"score": 1}}), second)
            rows = json.loads((root / "scientific-output-index.json").read_text())[
                "rows"
            ]
            self.assertTrue(
                any(
                    row["property"] == "stress_GPa" and row["value"] == 0.2
                    for row in rows
                )
            )
            self.assertTrue(
                any(
                    row["property"] == "uncertainty" and row["value"] is None
                    for row in rows
                )
            )

            third = freeze_cycle(root, 1, {"H00": {"score": 2}})
            self.assertNotEqual(second, third)
            (root / "agents/jobs.json").write_text('{"job_count":3}')
            fourth = freeze_cycle(root, 1, {"H00": {"score": 2}})
            self.assertNotEqual(third, fourth)

    def test_coordinator_archives_before_proposing_next_cycle(self):
        from campaign_agents import hypotheses

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"hypothesis_id": "H00", "composition": {}, "rationale": "test"}]
            hypotheses.start_cycle(root, 1, rows)
            run = hypotheses.cycle_dir(root, 1) / "H00/run"
            (run / "screened.extxyz").write_text("1\n\nW 0 0 0\n")

            def propose(*args):
                self.assertTrue(
                    (
                        hypotheses.cycle_dir(root, 1)
                        / "scientific-output/manifest.json"
                    ).is_file()
                )
                return rows

            with (
                patch.object(
                    hypotheses, "tick_branches", return_value={"scored": ["H00"]}
                ),
                patch.object(
                    hypotheses, "scores", return_value={"H00": {"score": 0.5}}
                ),
                patch.object(hypotheses, "propose", side_effect=propose),
            ):
                status = hypotheses.advance(
                    root / "campaign.yaml",
                    root,
                    campaign_data={"active_learning": {"max_hypothesis_cycles": 2}},
                    count=1,
                    max_concurrent=1,
                    use_llm=False,
                )
            self.assertEqual(status["opened_cycle"], 2)

    def test_final_driver_status_creates_archive_before_complete(self):
        from campaign_agents import hypotheses

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hypotheses.start_cycle(
                root, 1, [{"hypothesis_id": "H00", "composition": {}}]
            )
            with patch.object(
                hypotheses, "scores", return_value={"H00": {"score": None}}
            ):
                self.assertEqual(hypotheses.driver_status(root, 1), "complete")
            self.assertTrue(
                (
                    hypotheses.cycle_dir(root, 1) / "scientific-output/manifest.json"
                ).exists()
            )

    def test_files_metrics_rejections_and_checksum_survive_source_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "hypotheses/cycle-001/H00/run"
            run.mkdir(parents=True)
            structure = run / "screened.extxyz"
            structure.write_text("1\nProperties=species:S:1:pos:R:3\nW 0 0 0\n")
            metrics = {
                "structure_path": str(structure),
                "accepted": False,
                "energy_eV": -1.2,
                "missing_property": None,
            }
            (run / "screening.json").write_text(json.dumps(metrics))
            manifest = freeze_cycle(root, 1, {"H00": {"risk": 0.2}})
            saved = json.loads(manifest.read_text())
            self.assertEqual(len(saved["files"]), 2)
            link = saved["structure_metric_links"][0]
            self.assertFalse(link["figures_of_merit_record"]["accepted"])
            self.assertIsNone(link["figures_of_merit_record"]["missing_property"])
            structure.unlink()
            self.assertTrue(
                (manifest.parent / link["structures"]["structure_path"]).exists()
            )
            self.assertEqual(freeze_cycle(root, 1, {"H00": {"risk": 0.2}}), manifest)
            (manifest.parent / link["structures"]["structure_path"]).write_text(
                "tampered"
            )
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                freeze_cycle(root, 1, {})

    def test_unlinked_branch_scores_are_not_assigned_to_structures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "hypotheses/cycle-001/H00/run"
            run.mkdir(parents=True)
            (run / "result.json").write_text(
                json.dumps({"structure_path": "absent.extxyz", "score": 5})
            )
            manifest = json.loads(
                freeze_cycle(root, 1, {"H00": {"score": 4}}).read_text()
            )
            self.assertEqual(manifest["structure_metric_links"], [])
            self.assertEqual(len(manifest["unresolved_structure_references"]), 1)
            self.assertEqual(manifest["branch_screening_evidence"]["H00"]["score"], 4)
