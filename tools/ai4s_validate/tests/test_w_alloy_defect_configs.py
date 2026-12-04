"""Validate the rendered defect/NEB/KMC configs against the ENGINE's own pydantic models. Skipped when the engine with the
kinetics/defect-catalog PR is not importable (set PYTHONPATH to its src, with ase/pydantic available)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CAMP = ROOT / "campaigns" / "w-alloy-lux"
dc = pytest.importorskip("matsim_agents.workflows.defect_catalog")
nm = pytest.importorskip("matsim_agents.workflows.neb_mlip")
kr = pytest.importorskip("matsim_agents.workflows.kinetics_run")
pytest.importorskip("ase")
os.environ.setdefault("MATSIM_HYDRAGNN_LOGDIR", "/unset-for-plan")


def _render(*args):
    subprocess.run([sys.executable, str(CAMP / "stages" / "render_defect_configs.py"), *map(str, args)], check=True, capture_output=True)


def test_rendered_configs_validate_against_engine_models(tmp_path):
    cfg = dc.load_catalog_config(CAMP / "config" / "defect-catalog-lux.yaml")
    assert cfg.relax is not None and cfg.catalog.solutes == ("Ta", "Cr", "V", "Hf", "Mo") and cfg.catalog.transmutation == ("Re", "Os")
    assert cfg.catalog.gas is not None
    cat = tmp_path / "catalog"
    dc.generate_catalog(cfg, cat)
    _render("neb", cat, CAMP / "config" / "defect-neb-mlip-lux.yaml", tmp_path / "neb.yaml")
    neb = nm.load_neb_mlip_config(tmp_path / "neb.yaml")
    labels = {t.label for t in neb.transitions}
    assert {"hop-V1", "hop-V2_1nn", "hop-Ta-V_1nn", "hop-Re-V_1nn", "rotate-I_111"} <= labels
    plan = nm.plan_neb_mlip(neb)
    assert plan
    (tmp_path / "net.json").write_text("{}")
    _render("kmc", cat, CAMP / "config" / "kmc-lux.yaml", tmp_path / "net.json", tmp_path / "kmc.yaml")
    kmc = kr.load_kmc_config(tmp_path / "kmc.yaml")
    import json
    ids = {e["entry_id"] for e in json.loads((cat / "manifest.json").read_text())["entries"]}
    assert kmc.initial_state in ids and kmc.require == "exploratory"
    (tmp_path / "neb-out").mkdir()
    (tmp_path / "build.yaml").write_text((CAMP / "config" / "kmc-build-lux.yaml").read_text().replace("@@NEB_DIR@@", str(tmp_path / "neb-out")))
    assert kr.load_build_config(tmp_path / "build.yaml")


def test_kmc_initial_state_rejects_unknown_label(tmp_path):
    cfg = dc.load_catalog_config(CAMP / "config" / "defect-catalog-lux.yaml")
    dc.generate_catalog(cfg, tmp_path / "c")
    r = subprocess.run([sys.executable, str(CAMP / "stages" / "render_defect_configs.py"), "kmc", str(tmp_path / "c"),
                        str(CAMP / "config" / "kmc-lux.yaml"), "n.json", str(tmp_path / "k.yaml"), "NOPE"], capture_output=True)
    assert r.returncode != 0
