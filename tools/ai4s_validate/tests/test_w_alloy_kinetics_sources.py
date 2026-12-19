"""The campaign's kinetics-sources config must validate against the ENGINE's SourceBuildConfig (defect_sources.*.state is a
ClusterState mapping, not a 'v'/'i' label). Skipped when matsim_agents is not importable (put the pinned engine's src on
PYTHONPATH). Plain unittest: `make test` runs `unittest discover`."""
import copy
import importlib
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONF = ROOT / "campaigns" / "w-alloy-lux" / "config" / "kinetics-sources-lux.yaml"

try:
    bs = importlib.import_module("matsim_agents.workflows.radiation.build_sources")
except ImportError:
    bs = None


@unittest.skipIf(bs is None, "matsim_agents (workflows.radiation.build_sources) not importable; set PYTHONPATH to the pinned engine src")
class KineticsSourcesConfig(unittest.TestCase):
    def test_build_sources_validates_against_engine_model(self):
        section = yaml.safe_load(CONF.read_text())["build_sources"]
        cfg = bs.SourceBuildConfig.model_validate(section)
        self.assertEqual(cfg.defect_sources["vacancies"].state.n_vacancies, 1)
        self.assertEqual(cfg.defect_sources["interstitials"].state.n_interstitials, 1)

    def test_string_state_labels_are_rejected(self):
        section = copy.deepcopy(yaml.safe_load(CONF.read_text())["build_sources"])
        section["defect_sources"]["vacancies"]["state"] = "v"
        with self.assertRaises(Exception):
            bs.SourceBuildConfig.model_validate(section)


if __name__ == "__main__":
    unittest.main()
