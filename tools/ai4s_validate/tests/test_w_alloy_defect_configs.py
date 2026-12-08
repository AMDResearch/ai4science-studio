"""Validate the rendered defect/NEB/KMC configs against the ENGINE's own pydantic models. Skipped when the engine with the
kinetics/defect-catalog PR is not importable (set PYTHONPATH to its src, with ase/pydantic available).

Plain unittest (no pytest import): `make test` runs `unittest discover`, where pytest may not be installed."""
import importlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CAMP = ROOT / "campaigns" / "w-alloy-lux"
RENDER = CAMP / "stages" / "render_defect_configs.py"


def _import_or_none(name):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


dc = _import_or_none("matsim_agents.workflows.defect_catalog")
nm = _import_or_none("matsim_agents.workflows.neb_mlip")
kr = _import_or_none("matsim_agents.workflows.kinetics_run")
ENGINE_OK = all(m is not None for m in (dc, nm, kr, _import_or_none("ase")))


def _render(*args):
    subprocess.run([sys.executable, str(RENDER), *map(str, args)], check=True, capture_output=True)


@unittest.skipUnless(ENGINE_OK, "engine (matsim_agents with defect_catalog/neb_mlip/kinetics_run) and ase not importable")
class WAlloyDefectConfigs(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("MATSIM_HYDRAGNN_LOGDIR", "/unset-for-plan")
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_rendered_configs_validate_against_engine_models(self):
        tmp = self.tmp
        cfg = dc.load_catalog_config(CAMP / "config" / "defect-catalog-lux.yaml")
        self.assertIsNotNone(cfg.relax)
        self.assertEqual(cfg.catalog.solutes, ("Ta", "Cr", "V", "Hf", "Mo"))
        self.assertEqual(cfg.catalog.transmutation, ("Re", "Os"))
        self.assertIsNotNone(cfg.catalog.gas)
        self.assertIsNotNone(cfg.catalog.bubbles)  # engine #164 (in the pin): the stage no longer drops the block
        cat = tmp / "catalog"
        dc.generate_catalog(cfg, cat)
        _render("neb", cat, CAMP / "config" / "defect-neb-mlip-lux.yaml", tmp / "neb.yaml")
        neb = nm.load_neb_mlip_config(tmp / "neb.yaml")
        labels = {t.label for t in neb.transitions}
        self.assertLessEqual({"hop-V1", "hop-V2_1nn", "hop-Ta-V_1nn", "hop-Re-V_1nn", "rotate-I_111"}, labels)
        self.assertTrue(nm.plan_neb_mlip(neb))
        (tmp / "net.json").write_text("{}")
        _render("kmc", cat, CAMP / "config" / "kmc-lux.yaml", tmp / "net.json", tmp / "kmc.yaml")
        kmc = kr.load_kmc_config(tmp / "kmc.yaml")
        ids = {e["entry_id"] for e in json.loads((cat / "manifest.json").read_text())["entries"]}
        self.assertIn(kmc.initial_state, ids)
        self.assertEqual(kmc.require, "exploratory")
        (tmp / "neb-out").mkdir()
        build = (CAMP / "config" / "kmc-build-lux.yaml").read_text().replace("@@NEB_DIR@@", str(tmp / "neb-out"))
        (tmp / "build.yaml").write_text(build)
        self.assertTrue(kr.load_build_config(tmp / "build.yaml"))

    def test_kmc_initial_state_rejects_unknown_label(self):
        cfg = dc.load_catalog_config(CAMP / "config" / "defect-catalog-lux.yaml")
        dc.generate_catalog(cfg, self.tmp / "c")
        r = subprocess.run([sys.executable, str(RENDER), "kmc", str(self.tmp / "c"), str(CAMP / "config" / "kmc-lux.yaml"),
                            "n.json", str(self.tmp / "k.yaml"), "NOPE"], capture_output=True)
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
