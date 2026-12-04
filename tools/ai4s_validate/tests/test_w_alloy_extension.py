"""Static checks for the w-alloy-lux stage 3-7 extension (nothing here runs the engine)."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CAMP = ROOT / "campaigns" / "w-alloy-lux"
NEW = ["host_properties", "alloy_sro_mc", "finite_temperature", "cascades", "defect_catalog", "defect_neb_mlip", "kmc"]


def _stages():
    return {s["id"]: s for s in yaml.safe_load((CAMP / "campaign.yaml").read_text())["stages"]}


def test_new_stages_declared_with_executable_scripts():
    stages = _stages()
    for sid in NEW:
        assert sid in stages
        script = ROOT / stages[sid]["script"]
        assert script.is_file() and script.stat().st_mode & 0o111


def test_chain_references_existing_stages():
    stages = _stages()
    for sid in NEW:
        for nxt in stages[sid]["required_for_next"]:
            assert nxt in stages
    assert stages["host_properties"]["required_for_next"] == ["alloy_sro_mc", "finite_temperature"]


def test_dft_stays_disabled_and_compute_stages_need_approval():
    c = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    assert c["resources"]["dft"]["enabled"] is False
    for sid in NEW:
        s = _stages()[sid]
        if s["compute"]:
            assert s.get("needs_approval") is True


def test_assembler_builds_bundle_from_synthetic_outputs(tmp_path):
    d = tmp_path / "host" / "W"
    d.mkdir(parents=True)
    (d / "equilibrium.json").write_text(json.dumps({"converged": True, "bulk_energy_eV_atom": -12.9}))
    (d / "phonons.json").write_text(json.dumps({"n_atoms": 54, "n_imaginary": 0, "frequencies_THz": [0.0, 3.0, 5.0]}))
    out = tmp_path / "bundle.json"
    subprocess.run([sys.executable, str(CAMP / "stages" / "assemble_ft_bundle.py"), str(tmp_path), str(out), "300,600"], check=True)
    b = json.loads(out.read_text())
    assert b["schema"] == "matsim_agents.finite_temperature_bundle.v1"
    assert len(b["entries"]) == 2 and all(e["vibrational_frequencies_hz"] == [3e12, 5e12] for e in b["entries"])
