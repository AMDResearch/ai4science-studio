"""Static checks for the w-alloy-lux stage 3-7 extension (nothing here runs the engine).

Plain pytest-style functions, also collected by `make test` (`unittest discover`) through the load_tests adapter at the bottom
(it supplies `tmp_path`), so pytest need not be installed. Both runners work."""
import json
import os
import re
import subprocess
import sys
import tempfile
import inspect
import unittest
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CAMP = ROOT / "campaigns" / "w-alloy-lux"
NEW = ["host_properties", "alloy_sro_mc", "finite_temperature", "cascades", "defect_catalog", "defect_neb_mlip", "kmc"]


def _require(*modules):
    """Skip (not fail) a test that needs a science dependency (ase, numpy, matsim_agents, ...) not installed in
    this interpreter. These are meant to run where matsim-agents' own deps are on PYTHONPATH (e.g.
    `make test PYTHONPATH=tools:<pin>/src`); the lightweight CI job only validates manifests, schema and docs
    and has neither ase nor numpy. Plain unittest.SkipTest, not pytest.skip: pytest need not be installed."""
    import importlib

    for name in modules:
        try:
            importlib.import_module(name)
        except ImportError:
            raise unittest.SkipTest(f"{name} not installed") from None


def _stages():
    return {s["id"]: s for s in yaml.safe_load((CAMP / "campaign.yaml").read_text())["stages"]}


def test_clean_seed1_recipe_arguments(tmp_path):
    module = _phase_study_module("finetune_recipe")
    dataset = tmp_path / "train.extxyz"
    dataset.touch()
    dataset.with_name("validation.extxyz").touch()
    arguments = module.recipe_arguments(["--dataset", str(dataset), "--magnetic-moment-head"])
    assert "--train-at-predicted-moments" in arguments
    for option, value in (("--seed", "1"), ("--epochs", "150"),
                          ("--lr", "1e-5"), ("--batch-size", "8"),
                          ("--shear-stress-weight", "3"),
                          ("--early-stopping-patience", "12")):
        assert arguments[arguments.index(option) + 1] == value
    assert arguments[arguments.index("--validation-dataset") + 1] == str(dataset.with_name("validation.extxyz"))
    control = module.recipe_arguments(["--dataset", str(dataset), "--seed", "7"])
    assert "--train-at-predicted-moments" not in control
    assert control[control.index("--seed") + 1] == "7"
    capped = module.recipe_arguments(["--dataset", str(dataset), "--epochs", "300",
                                      "--early-stopping-patience", "0"])
    assert capped[capped.index("--epochs") + 1] == "150"
    assert capped[capped.index("--early-stopping-patience") + 1] == "12"


def test_clean_seed1_campaign_default():
    campaign = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    assert campaign["inputs"]["FT_INIT"]["default"].endswith("full-train-20261218-clean-e300/f-sd3-pm-s1/model")
    assert campaign["inputs"]["MATSIM_FT_DATA"]["default"].endswith("full-train-20261218-clean/data")
    assert "FT_CONTROL_INIT" not in campaign["inputs"]


def test_finetune_rejects_control_before_launch():
    result = subprocess.run(["bash", str(CAMP / "stages/monitor_finetune.sh")],
                            env={**os.environ, "FT_VARIANTS": "ctl:1:0"},
                            capture_output=True, text=True)
    assert result.returncode == 5
    assert "only magnetic moment-head" in result.stderr
    stage = (CAMP / "stages/finetune.sh").read_text()
    assert 'VARIANTS="${FT_VARIANTS:-mag:${FT_STRESS_WEIGHT}:2}"' in stage
    assert "CONTROL_INIT" not in stage


def _phase_study_module(name):
    import importlib.util
    sys.path.insert(0, str(CAMP / "stages"))
    spec = importlib.util.spec_from_file_location(name, CAMP / "stages" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ase_md_restart_matches_seeded_uninterrupted_nvt(tmp_path):
    import pytest
    import numpy as np
    pytest.importorskip("ase")
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.io import read
    module = _phase_study_module("ase_md")
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    settings = {"ensemble": "NVT", "temperature_K": 300, "timestep_fs": 0.5,
        "friction_per_fs": 0.01, "equilibration_steps": 4, "production_steps": 12,
        "sample_interval": 2, "checkpoint_interval": 2, "seed": 7, "record_stress": True}
    module.run(atoms.copy(), EMT(), settings, {"model": "test"}, tmp_path / "full")
    module.run(atoms.copy(), EMT(), settings, {"model": "test"}, tmp_path / "split", maximum_steps=8)
    result = module.run(atoms.copy(), EMT(), settings, {"model": "test"}, tmp_path / "split", resume=True)
    full = read(tmp_path / "full/restart-000000000016.traj")
    resumed = read(tmp_path / "split/restart-000000000016.traj")
    np.testing.assert_allclose(full.positions, resumed.positions, atol=1e-12)
    np.testing.assert_allclose(full.get_momenta(), resumed.get_momenta(), atol=1e-12)
    assert result["production_samples"] == 6
    state = json.loads((tmp_path / "split/restart.json").read_text())
    for row in state["samples"]:
        assert np.isclose(row["pressure_GPa"], -np.trace(row["stress_GPa"]) / 3)
    with pytest.raises(ValueError, match="identity changed"):
        module.run(atoms.copy(), EMT(), settings, {"model": "other"}, tmp_path / "split", resume=True)


def test_ase_md_nve_records_drift_without_thermostat(tmp_path):
    import pytest
    import math
    pytest.importorskip("ase")
    from ase.build import bulk
    from ase.calculators.emt import EMT
    module = _phase_study_module("ase_md")
    settings = {"ensemble": "NVE", "temperature_K": 100, "timestep_fs": 0.1,
        "friction_per_fs": 0.01, "equilibration_steps": 2, "production_steps": 8,
        "sample_interval": 2, "checkpoint_interval": 2, "seed": 7, "record_stress": False}
    result = module.run(bulk("Cu", "fcc", a=3.6, cubic=True), EMT(), settings, {"model": "test"}, tmp_path)
    assert result["complete"] and math.isfinite(result["energy_drift_eV_atom_ps"])
    assert result["production_samples"] == 4
    with pytest.raises(ValueError, match="existing MD output"):
        module.run(bulk("Cu", "fcc", a=3.6, cubic=True), EMT(), settings, {"model": "test"}, tmp_path)


def test_magnetic_calibration_parser_requires_vector_and_penalty_evidence():
    import pytest
    module = _phase_study_module("magnetic_calibration")
    text = """convergence has been achieved
 constraint energy (Ry) = 0.000001
 ! total energy = -10.0 Ry
 atom number 1 relative position : 0 0 0
 magnetization : 0.0 0.0 0.1
 magnetization/charge: 0.0 0.0 0.02
 constrained moment : 0.0 0.0 0.1
 JOB DONE.
"""
    result = module.parse_output(text, 1)
    assert result["scf_converged"] and result["job_done"]
    assert result["moments"][0]["integrated_moment_muB"] == [0, 0, 0.1]
    with pytest.raises(ValueError, match="missing"):
        module.parse_output(text.replace("constraint energy (Ry)", "unknown"), 1)


def test_magnetic_calibration_uses_only_the_final_complete_moment_report():
    import pytest
    module = _phase_study_module("magnetic_calibration")
    header = "convergence has been achieved\n constraint energy (Ry) = 1d-6\n ! total energy = -1d1 Ry\n"
    def atom(index, value):
        return (f" atom number {index} relative position : 0 0 0\n"
                f" magnetization : 0 0 {value}\n constrained moment : 0 0 0.1\n")
    early = atom(1, 0.1) + atom(2, 0.2)
    incomplete = header + early + atom(1, 0.3) + "JOB DONE.\n"
    with pytest.raises(ValueError, match="complete atom-resolved"):
        module.parse_output(incomplete, 2)
    complete = module.parse_output(header + early + atom(1, 0.3) + atom(2, 0.4) + "JOB DONE.\n", 2)
    assert [row["integrated_moment_muB"][2] for row in complete["moments"]] == [0.3, 0.4]
    assert complete["raw_total_energy_eV"] == -10 * module.RY_EV
    with pytest.raises(ValueError, match="duplicate"):
        module.parse_output(header + early + atom(2, 0.5) + "JOB DONE.\n", 2)


def test_magnetic_calibration_collection_never_silently_accepts_unverified_conventions(tmp_path):
    module = _phase_study_module("magnetic_calibration")
    case = tmp_path / "cases/test"
    case.mkdir(parents=True)
    (case / "pw.in").write_text("constrained input")
    import hashlib
    record = {"frame_id": "test", "path": "cases/test", "n_atoms": 1,
              "input_sha256": hashlib.sha256((case / "pw.in").read_bytes()).hexdigest(),
              "requested_constraint_vectors": [[0, 0, 0.1]], "ordinary_training_eligible": False}
    (tmp_path / "manifest.json").write_text(json.dumps({"cases": [record], "collection_policy": {
        "local_moment_definition_verified": False, "energy_convention_verified": False}}))
    (case / "pw.out").write_text("""convergence has been achieved
 constraint energy (Ry) = 0.000001
 ! total energy = -10 Ry
 atom number 1 relative position : 0 0 0
 magnetization : 0 0 0.1
 constrained moment : 0 0 0.1
 JOB DONE.
""")
    assert module.collect(tmp_path) == 1
    result = json.loads((tmp_path / "calibration-results.json").read_text())
    assert not result["ordinary_training_eligible"]
    assert not result["cases"][0]["calibration_ready"]
    assert "conventions require verification" in result["cases"][0]["rejection_reason"]


def test_magnetic_calibration_species_preserve_opposite_vector_targets():
    import pytest
    pytest.importorskip("ase")
    from ase import Atoms
    module = _phase_study_module("magnetic_calibration")
    atoms = Atoms("Cr2", positions=[[0, 0, 0], [1.4, 1.4, 1.4]], cell=[2.8]*3, pbc=True)
    protocol = {"ecutwfc_ry": 180, "ecutrho_ry": 2160, "functional": "PBE", "degauss_ry": 0.01,
                "lambda_ry": 0.1, "conv_thr": 1e-9, "kpts": [6, 6, 6], "pseudopotentials": {"Cr": "Cr.UPF"}}
    text = module.render(atoms, [[0, 0, 0.1], [0, 0, -0.1]], protocol, Path("/pseudo"))
    assert "Cr1" in text and "Cr2" in text and "'atomic'" in text
    assert "noncolin" in text and "angle1(2)" in text


def _complete_phase_evidence():
    source = {"converged": True, "source": "synthetic-regression", "model_sha256": "test-model",
              "structure_sha256": "structure", "temperature_K": 300}
    electronic = {**source, "energy_reference": "test-reference", "definition": "F_el(T)-F_el(0)",
                  "delta_free_energy_eV_atom": -0.01, "uncertainty_eV_atom": 0.001}
    integration = {**source, "volume_A3_per_atom": 16, "ensemble": "NVT", "reference": "classical_harmonic", "units": "eV/atom",
                   "quadrature_converged": True, "uncertainty_eV_atom": 0.001,
                   "points": [{**source, "lambda": coordinate, "mean_delta_U_eV_atom": 2 * coordinate,
                               "effective_samples": 100, "standard_error_eV_atom": 0.001}
                              for coordinate in (0, 0.5, 1)]}
    sample = {**source, "magnetic_state": "nonmagnetic", "volume_A3_per_atom": 16,
              "reference_kind": "stable_harmonic", "electronic": electronic, "anharmonic": integration,
              "phonons": {**source, "dynamically_stable": True, "numerically_converged": True,
                          "quantum_free_energy_eV_atom": -0.1}}
    phase = {"phase_id": "W-bcc", "formula": "W2", "n_atoms": 2, "model_sha256": "test-model",
             "energy_reference": "test-reference", "volume_A3_per_atom": 16,
             "ensemble_complete": True, "ensemble_basis": "synthetic one-state ensemble",
             "configurations": [{"relaxed": True, "structure_sha256": "structure", "degeneracy": 1,
                                 "magnetic_ensemble_complete": True, "magnetic_states": [{
                                     "magnetic_state": "nonmagnetic", "degeneracy": 1,
                                     "static_energy_eV_atom": -8, "temperatures": [sample]}]}]}
    return {"temperatures_K": [300], "target_formula": "W", "model_sha256": "test-model",
            "energy_reference": "test-reference", "phases": [phase]}


def test_complete_phase_free_energy_includes_all_contributions():
    import math
    module = _phase_study_module("phase_free_energy")
    plan = _complete_phase_evidence()
    bundle = module.assemble(plan)
    assert math.isclose(bundle["entries"][0]["configurational_free_energy_eV_per_atom"], -7.11)
    entropy = module.partition([{"free_energy_eV_atom": 1, "degeneracy": 2}], 300, 2)
    assert math.isclose(entropy, 1 - module.KB * 300 * math.log(2) / 2)


def test_partition_normalization_is_invariant_to_explicit_degeneracy_expansion():
    import math
    module = _phase_study_module("phase_free_energy")
    combined = module.partition([{"free_energy_eV_atom": -8, "degeneracy": 3}], 1200, 54)
    expanded = module.partition([{"free_energy_eV_atom": -8, "degeneracy": 1}] * 3, 1200, 54)
    assert math.isclose(combined, expanded, abs_tol=1e-14)
    shifted = module.partition([{"free_energy_eV_atom": -7, "degeneracy": 3}], 1200, 54)
    assert math.isclose(shifted - combined, 1, abs_tol=1e-14)


def test_continuous_spin_correction_requires_validation_of_omitted_physics():
    module = _phase_study_module("phase_free_energy")
    plan = _complete_phase_evidence()
    configuration = plan["phases"][0]["configurations"][0]
    configuration["magnetic_approximation"] = "separable_classical_spin"
    state = configuration["magnetic_states"][0]
    state["spin_reference_energy_eV_atom"] = 0
    spin = {"converged": True, "source": "synthetic-spin", "structure_sha256": "structure",
            "energy_reference": "test-reference", "temperature_K": 300,
            "definition": "F_spin(T)-E_spin(reference)", "exchange_model_id": "synthetic",
            "reference_spin_energy_eV_atom": 0, "delta_free_energy_eV_atom": -0.01,
            "uncertainty_eV_atom": 0.001}
    state["temperatures"][0]["continuous_spin"] = spin
    try:
        module.assemble(plan)
    except ValueError as error:
        assert "spin Hamiltonian validation" in str(error)
    else:
        raise AssertionError("unvalidated separable spin Hamiltonian accepted")
    spin["validity"] = {"converged": True, "source": "synthetic-validation", "temperature_range_K": [200, 400],
                        "exchange_validated": True, "longitudinal_effects_assessed": True,
                        "spin_lattice_coupling_assessed": True}
    assert module.assemble(plan)["entries"]


def test_gibbs_volume_minimum_is_bracketed_and_pressure_dependent():
    import math
    module = _phase_study_module("phase_free_energy")
    volumes = [14, 15, 16, 17, 18]
    energies = [0.1 * (value - 16) ** 2 for value in volumes]
    result = module.gibbs_minimum(volumes, energies, 0, 1e-8)
    assert math.isclose(result["volume_A3_per_atom"], 16)
    assert module.gibbs_minimum(volumes, energies, 1, 1e-8)["volume_A3_per_atom"] < 16
    try:
        module.gibbs_minimum(volumes, [1, 2, 3, 4, 5], 0, 1e-8)
    except ValueError:
        pass
    else:
        raise AssertionError("unbracketed Gibbs minimum was accepted")


def test_scientific_convergence_requires_matched_controls_and_small_spread():
    module = _phase_study_module("phase_free_energy")
    studies = {name: {"converged": True, "source": "synthetic-study", "controls": [1, 2],
                      "free_energy_eV_atom": [-8, -8.0001], "tolerance_eV_atom": 0.001}
               for name in ("system_size", "sampling_length", "independent_replicas", "coupling_grid")}
    assert all(row["passed"] for row in module.assess_convergence(studies).values())
    studies["system_size"]["free_energy_eV_atom"] = [-8, -7]
    assert not module.assess_convergence(studies)["system_size"]["passed"]


def test_workflow_resume_invalidates_changed_inputs(tmp_path):
    import hashlib
    from unittest import mock
    module = _phase_study_module("phase_workflow")
    model = tmp_path / "model.pk"
    model.write_text("model")
    evidence = tmp_path / "evidence.json"
    evidence.write_text("first")
    output = tmp_path / "report.json"
    plan = {"model_identity": "synthetic", "model_files": {"model.pk": hashlib.sha256(model.read_bytes()).hexdigest()},
            "completion_artifact": "report.json", "resources": {
                "nodes": 1, "walltime": "00:10:00", "node_hours": 1/6, "gpus": 0, "partition": "batch"},
            "tasks": [{"id": "reduce", "script": "phase_free_energy.py", "arguments": [],
                       "inputs": ["evidence.json"], "outputs": ["report.json"], "timeout_seconds": 120}]}
    def run(*args, **kwargs):
        output.write_text(evidence.read_text())
        return subprocess.CompletedProcess(args[0], 0)
    with mock.patch.object(module.subprocess, "run", side_effect=run) as launch:
        module.execute(plan, tmp_path, tmp_path / "state")
        module.execute(plan, tmp_path, tmp_path / "state")
        assert launch.call_count == 1
        evidence.write_text("second")
        module.execute(plan, tmp_path, tmp_path / "state")
        assert launch.call_count == 2
    model.write_text("changed-model")
    try:
        module.execute(plan, tmp_path, tmp_path / "state")
    except ValueError as error:
        assert "model files changed" in str(error)
    else:
        raise AssertionError("changed model reused a cached calculation")


def test_workflow_rejects_stale_outputs_and_recovers_after_timeout(tmp_path):
    import hashlib
    from unittest import mock
    module = _phase_study_module("phase_workflow")
    model = tmp_path / "model.pk"
    model.write_text("model")
    evidence = tmp_path / "evidence.json"
    evidence.write_text("first")
    output = tmp_path / "report.json"
    plan = {"model_identity": "synthetic", "model_files": {"model.pk": hashlib.sha256(model.read_bytes()).hexdigest()},
            "completion_artifact": "report.json", "resources": {
                "nodes": 1, "walltime": "00:10:00", "node_hours": 1/6, "gpus": 0, "partition": "batch"},
            "tasks": [{"id": "reduce", "script": "phase_free_energy.py", "arguments": [],
                       "inputs": ["evidence.json"], "outputs": ["report.json"], "timeout_seconds": 120}]}
    state_dir = tmp_path / "state"
    def successful(*args, **kwargs):
        output.write_text(evidence.read_text())
        return subprocess.CompletedProcess(args[0], 0)
    with mock.patch.object(module.subprocess, "run", side_effect=successful):
        module.execute(plan, tmp_path, state_dir)
    assert module.workflow_complete(plan, tmp_path, state_dir)
    output.write_text("tampered")
    assert not module.workflow_complete(plan, tmp_path, state_dir)
    evidence.write_text("second")
    with mock.patch.object(module.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
        try:
            module.execute(plan, tmp_path, state_dir)
        except ValueError as error:
            assert "failed" in str(error)
        else:
            raise AssertionError("zero-exit task reused an old output")
    assert not output.exists()
    assert list(tmp_path.glob("report.json.superseded-*"))
    with mock.patch.object(module.subprocess, "run", side_effect=subprocess.TimeoutExpired("task", 120)):
        try:
            module.execute(plan, tmp_path, state_dir)
        except ValueError:
            pass
        else:
            raise AssertionError("timed-out task accepted")
    state = json.loads((state_dir / "workflow-state.json").read_text())
    assert state["reduce"]["exit_code"] == 124
    assert not module.workflow_complete(plan, tmp_path, state_dir)
    with mock.patch.object(module.subprocess, "run", side_effect=successful):
        module.execute(plan, tmp_path, state_dir)
    assert output.read_text() == "second"
    assert module.workflow_complete(plan, tmp_path, state_dir)


def test_hull_uncertainty_uses_explicit_covariance():
    import pytest
    module = _phase_study_module("phase_free_energy")
    try:
        from matsim_agents.science.thermodynamics.finite_temperature import FiniteTemperatureEntry
    except ImportError:
        pytest.skip("pinned engine not importable")
    entries = [FiniteTemperatureEntry(phase_id=name, formula="W", method_signature="test", temperature_K=300,
               temperature_sampled=True, static_energy_eV_per_atom=0,
               configurational_free_energy_eV_per_atom=energy, free_energy_uncertainty_eV_per_atom=0.01)
               for name, energy in (("bcc", -8), ("fcc", -7.9))]
    settings = {"target_phase_id": "bcc", "samples": 100, "covariance_eV2_atom2": [[0.0001, 0], [0, 0.0001]],
                "entry_order": [["bcc", 300], ["fcc", 300]], "source": "synthetic",
                "covariance_basis": "independent synthetic errors", "stability_tolerance_eV_atom": 0.001, "seed": 7}
    result = module.hull_uncertainty(entries, [300], "W", settings)
    assert result["points"][0]["probability_within_stability_tolerance"] == 1
    settings["target_phase_id"] = "fcc"
    unstable = module.hull_uncertainty(entries, [300], "W", settings)
    assert unstable["points"][0]["probability_within_stability_tolerance"] == 0
    settings["covariance_eV2_atom2"] = [[0, 0], [0, 0]]
    with pytest.raises(ValueError, match="understates"):
        module.hull_uncertainty(entries, [300], "W", settings)


def test_pressure_phase_assembly_uses_complete_volume_evidence():
    import copy
    import math
    module = _phase_study_module("phase_free_energy")
    plan = _complete_phase_evidence()
    phase = plan["phases"][0]
    samples = []
    for volume in [14, 15, 16, 17, 18]:
        sample = copy.deepcopy(phase)
        sample["volume_A3_per_atom"] = volume
        state = sample["configurations"][0]["magnetic_states"][0]
        state["static_energy_eV_atom"] += 0.1 * (volume - 16) ** 2
        evidence = state["temperatures"][0]
        evidence["volume_A3_per_atom"] = volume
        evidence["anharmonic"]["volume_A3_per_atom"] = volume
        sample["shape_relaxation"] = {"converged": True, "source": "synthetic-shape",
            "model_sha256": "test-model", "temperature_grid_K": [300.0], "pressure_GPa": 0,
            "volume_A3_per_atom": volume,
            "internal_coordinates_relaxed": True, "max_deviatoric_stress_GPa": 0.001}
        samples.append(sample)
    phase["volume_samples"] = samples
    phase["volume_grid_converged"] = True
    plan.update(pressure_GPa=0, volume_fit_tolerance_eV_atom=1e-8, hydrostatic_stress_tolerance_GPa=0.01)
    bundle = module.assemble(plan)
    assert math.isclose(bundle["entries"][0]["configurational_free_energy_eV_per_atom"], -7.11)
    assert "constant-pressure" in bundle["notes"]["scope"]


def test_absolute_einstein_reference_matches_classical_oscillator():
    import math
    from scipy.constants import h, atomic_mass, Boltzmann
    module = _phase_study_module("absolute_reference")
    actual = module.einstein_free_energy([184], 1000, 2, 100)
    frequency = math.sqrt(2 * 1.602176634e-19 / 1e-20 / (184 * atomic_mass)) / (2 * math.pi)
    expected = 3 * module.KB * 1000 * math.log(h * frequency / (Boltzmann * 1000))
    assert math.isclose(actual, expected, rel_tol=1e-12)
    assert module.einstein_free_energy([184], 1000, 2, 0.01) > actual


def test_continuous_spin_energy_convention_and_unit_directions():
    import numpy as np
    module = _phase_study_module("continuous_spin")
    spins = np.array([[0, 0, 1.0], [0, 0, 1.0]])
    assert module.energy(spins, [(0, 1, 0.1)], 0) == -0.1
    spins[1] *= -1
    assert module.energy(spins, [(0, 1, 0.1)], 0) == 0.1
    vectors = np.array([module.direction(np.random.default_rng(seed)) for seed in range(1000)])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert abs(vectors[:, 2].mean()) < 0.1


def test_thermal_shape_preserves_volume_and_removes_only_deviatoric_stress():
    import numpy as np
    module = _phase_study_module("thermal_shape")
    cell = np.diag([3., 4., 5.])
    updated = module.strain_update(cell, np.diag([1., -1., 0.]), 0.01, 0.05)
    assert np.isclose(np.linalg.det(updated), np.linalg.det(cell), rtol=1e-12)
    assert updated[0, 0] < cell[0, 0] and updated[1, 1] > cell[1, 1]
    assert np.allclose(module.deviatoric(np.eye(3) * 5), 0)
    mean, error = module.blocked_mean(np.ones((64, 3, 3)), 8)
    assert np.allclose(mean, 1) and np.allclose(error, 0)


def test_coupled_magnetism_contains_longitudinal_and_distance_dependence():
    import numpy as np
    import pytest
    pytest.importorskip("ase")
    module = _phase_study_module("spin_lattice")
    model = {"onsite": [{"a2_eV_muB2": 1, "a4_eV_muB4": 2}] * 2,
             "pairs": [{"sites": [0, 1], "J0_eV_muB2": 0.5, "dJ_dr_eV_muB2_A": 0.2,
                        "reference_distance_A": 2}]}
    moments = np.array([[0, 0, 1.], [0, 0, 1.]])
    first = module.magnetic_energy([[0, 0, 0], [2, 0, 0]], moments, np.eye(3)*10, model)
    second = module.magnetic_energy([[0, 0, 0], [3, 0, 0]], moments, np.eye(3)*10, model)
    assert np.isclose(first, 5.5) and np.isclose(second, 5.3)
    assert not np.isclose(module.magnetic_energy([[0, 0, 0], [2, 0, 0]], moments/2, np.eye(3)*10, model), first)


def test_representative_configurations_are_not_a_partition_function():
    module = _phase_study_module("phase_free_energy")
    plan = _complete_phase_evidence()
    plan["phases"][0]["ensemble_complete"] = False
    try:
        module.assemble(plan)
    except ValueError as error:
        assert "representative subset" in str(error)
    else:
        raise AssertionError("incomplete configurational ensemble was accepted")


def test_absolute_reference_requires_classical_statistics_and_complete_basin_weights():
    module = _phase_study_module("phase_free_energy")
    plan = _complete_phase_evidence()
    configuration = plan["phases"][0]["configurations"][0]
    sample = configuration["magnetic_states"][0]["temperatures"][0]
    sample["reference_kind"] = "finite_temperature_absolute"
    sample["absolute_free_energy"] = {
        "converged": True, "source": "analytic-reference", "model_sha256": "test-model",
        "structure_sha256": "structure", "temperature_K": 300, "volume_A3_per_atom": 16,
        "normalization_established": True, "quantum_statistics": "classical",
        "reference": "bounded_labelled_Einstein", "contains": ["static", "vibrational", "anharmonic"],
        "free_energy_eV_atom": -8, "uncertainty_eV_atom": 0.001,
    }
    for stage in ("statistics", "assignment"):
        try:
            module.assemble(plan)
        except ValueError:
            if stage == "statistics":
                plan["nuclear_statistics"] = "classical"
            else:
                configuration["basin_assignment_complete"] = True
                configuration["basin_assignment_evidence"] = {"converged": True,
                    "source": "synthetic-labelled-enumeration", "measure": "labelled_sites_no_factorial"}
        else:
            raise AssertionError(f"missing {stage} normalization was accepted")
    result = module.assemble(plan)
    assert result["notes"]["nuclear_statistics"] == "classical"


def test_phase_free_energy_refuses_missing_and_mismatched_terms():
    module = _phase_study_module("phase_free_energy")
    for mutation in ("model", "electronic", "magnetic", "quadrature", "temperature"):
        plan = _complete_phase_evidence()
        phase = plan["phases"][0]
        configuration = phase["configurations"][0]
        sample = configuration["magnetic_states"][0]["temperatures"][0]
        if mutation == "model":
            phase["model_sha256"] = "other"
        elif mutation == "electronic":
            sample["electronic"]["converged"] = False
        elif mutation == "magnetic":
            configuration["magnetic_ensemble_complete"] = False
        elif mutation == "quadrature":
            sample["anharmonic"]["quadrature_converged"] = False
        else:
            sample["temperature_K"] = 600
        try:
            module.assemble(plan)
        except ValueError:
            continue
        raise AssertionError(f"incomplete {mutation} evidence was accepted")


def test_electronic_free_energy_constant_dos_sommerfeld_limit():
    import math
    import numpy as np
    module = _phase_study_module("electronic_free_energy")
    energies = np.linspace(-10, 10, 20001)
    result = module.correction(energies, np.full(len(energies), 2), 20, 1000, 1)
    expected = -math.pi ** 2 / 6 * 2 * (module.KB * 1000) ** 2
    assert abs(result["delta_free_energy_eV_atom"] - expected) < 1e-5
    assert abs(result["chemical_potential_eV"]) < 1e-8


def test_anharmonic_block_statistics_and_effective_samples():
    module = _phase_study_module("anharmonic_integration")
    assert module.block_statistics([2.0] * 64, 8) == (2.0, 0.0)
    assert module.effective_samples([2.0] * 64) == 64


def test_qualification_reserves_full_walltime_and_disallows_production_tolerance_override():
    for name in ("mlip_qualification", "pooled_qualification"):
        stage = _stages()[name]
        assert stage["node_hours"] == 12
        assert stage["walltime"] == "12:00:00"
    result = subprocess.run([
        sys.executable, str(CAMP / "stages/check_vacancy_migration.py"),
        "--mlip-config", "/unused", "--a", "3.18", "--out", "/unused", "--fmax", "0.05",
    ], capture_output=True, text=True)
    assert result.returncode == 2
    assert "integration-test mode" in result.stderr


def test_cascade_yields_have_targeted_coverage_and_explicit_exclusions():
    template = (CAMP / "config/cascade-mlip-lux.yaml").read_text()
    coverage = yaml.safe_load(next(line for line in template.splitlines() if line.startswith("spectrum_coverage:")))
    sources = yaml.safe_load((CAMP / "config/kinetics-sources-lux.yaml").read_text())["cascade_sources"]
    assert coverage["spectrum_coverage"]["coverage_cascades"] >= sources["minimum_bin_realizations"]
    assert coverage["spectrum_coverage"]["strategy"] == "rate_first"
    assert sources["on_uncovered"] == "exclude"


def test_mobility_reduction_uses_hop_rates_and_records_fallbacks(tmp_path):
    import importlib.util
    import math
    spec = importlib.util.spec_from_file_location("kinetics_inputs", CAMP / "stages/kinetics_inputs.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    config = {"temperature_K": 1000, "states": {"v": {"n_vacancies": 1, "environment": "bulk"}},
              "transition_network": {}, "mobilities": [
                  {"state": "v", "migration_barrier_eV": 1.55, "prefactor_m2_s": 1e-10},
                  {"state": "i", "migration_barrier_eV": 0.35, "prefactor_m2_s": 1e-10, "evidence_ref": "literature"},
              ]}
    event = {"source_id": "s", "target_id": "t", "transition_id": "hop", "multiplicity": 2,
             "attempt_frequency_hz": 1e13, "provenance": {"hop_distance": "2"},
             "evidence": {"forward_barrier_eV": 0, "neb_state": "converged_unqualified"}}
    network = {"states": [{"state_id": "s", "config_id": "vac"},
                          {"state_id": "t", "config_id": "vac->hop"}], "events": [event]}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "network.json").write_text(json.dumps(network))
    (tmp_path / "manifest.json").write_text(json.dumps({"entries": [{"entry_id": "vac", "ref_keys": ["V"]}]}))
    helper.prepare_network(tmp_path / "config.yaml", tmp_path / "network.json", tmp_path / "manifest.json", tmp_path / "out.yaml")
    mobility = yaml.safe_load((tmp_path / "out.yaml").read_text())["mobilities"][0]
    assert math.isclose(mobility["diffusivity_m2_s"], 1e13 * 2 * (2e-10) ** 2 / 6)
    assert "migration_barrier_eV" not in mobility
    provenance = json.loads((tmp_path / "mobility-provenance.json").read_text())
    assert provenance["contributions"][0]["event"] == "hop"
    assert provenance["literature_fallbacks"][0]["state"] == "i"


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
    assert stages["host_properties"]["required_for_next"] == [
        "alloy_sro_mc", "finite_temperature", "cascades", "defect_catalog", "cascade_tde", "md_thermal_expansion",
    ]


def test_dft_flag_is_boolean_and_compute_stages_need_approval():
    # resources.dft.enabled is a user decision (off/on 2026-12-04); only its type is checked here.
    c = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    assert isinstance(c["resources"]["dft"]["enabled"], bool)
    for sid in NEW:
        s = _stages()[sid]
        if s["compute"]:
            assert s.get("needs_approval") is True


FIX = Path(__file__).parent / "fixtures" / "engine_w_properties"   # built from the engine's own result models, see gen_engine_fixtures.py


def _host_dir(tmp_path):
    d = tmp_path / "host" / "W"
    d.mkdir(parents=True)
    for f in FIX.glob("*.json"):
        (d / f.name).write_text(f.read_text())
    return d


def test_fixture_uses_engine_stage_file_names():
    assert {f.stem for f in FIX.glob("*.json")} >= {
        "equilibrium", "phonons", "surface_110", "surface_100", "stacking_fault_gsf_110_111",
        "grain_boundary_sigma5_310", "diffusion_dumbbell", "alloy"}


def test_literature_checker_reads_real_engine_files(tmp_path):
    d = _host_dir(tmp_path)
    r = subprocess.run([sys.executable, str(CAMP / "stages" / "check_w_literature.py"), str(d)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
    assert "NOT FOUND" not in r.stdout and "OUTSIDE" not in r.stdout
    assert "alpha(300K): 4.5e-06" in r.stdout and "Sigma5(310) GB: 2.4" in r.stdout
    (d / "surface_110.json").unlink()
    r = subprocess.run([sys.executable, str(CAMP / "stages" / "check_w_literature.py"), str(d)], capture_output=True, text=True)
    assert r.returncode == 1 and "gamma(110): NOT FOUND" in r.stdout


def test_alloy_fit_check_flags_unqualified(tmp_path):
    d = tmp_path / "alloy"
    d.mkdir()
    a = json.loads((FIX / "alloy.json").read_text())
    (d / "alloy.json").write_text(json.dumps(a))
    run = lambda thr: subprocess.run([sys.executable, str(CAMP / "stages" / "check_alloy_fit.py"), str(d / "alloy.json"), thr], capture_output=True, text=True)
    ok = run("5")
    assert ok.returncode == 0 and "multi-body" in ok.stdout
    bad = run("2")      # fixture LOO is 2.5 meV/atom
    assert bad.returncode == 1 and "UNQUALIFIED" in bad.stdout
    assert json.loads((d / "alloy-qualification.json").read_text())["mc_qualified"] is False


def test_mlip_stages_declare_backend_and_hydragnn_skips_mace_overlay():
    stages = _stages()
    for sid in ("host_properties", "alloy_sro_mc", "cascades", "defect_neb_mlip"):
        assert stages[sid]["mlip_backend"] == "hydragnn"
    sys.path.insert(0, str(ROOT / "tools"))
    from ai4s_validate.campaign_render import summarize
    info = summarize(CAMP / "campaign.yaml", {"HOME": "/h"}, ROOT)["container"]
    assert info["overlays"]["mace"]["needed"] is False


def test_overlay_needed_when_backend_unspecified_or_mace():
    sys.path.insert(0, str(ROOT / "tools"))
    from ai4s_validate.campaign_render import overlay_needed
    ov = {"needed_for": ["mlip"], "backend": "mace"}
    mk = lambda **kw: {"stages": [{"uses": ["mlip"], **kw}]}
    assert overlay_needed(ov, mk()) and overlay_needed(ov, mk(mlip_backend="mace"))
    assert not overlay_needed(ov, mk(mlip_backend="hydragnn"))


def _git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *a], check=True, capture_output=True, text=True).stdout.strip()


def _pin_run(repo, want):
    script = f'export MATSIM_AGENTS_REPO={repo} MATSIM_PY={sys.executable} ENGINE_COMMIT={want}; source {CAMP}/stages/_common.sh; require_engine_pin; echo PIN_OK'
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


def test_pin_check_with_fake_repo(tmp_path):
    repo = tmp_path / "eng"
    (repo / "src" / "matsim_agents").mkdir(parents=True)
    (repo / "src" / "matsim_agents" / "__init__.py").write_text("")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "a")
    pin = _git(repo, "rev-parse", "HEAD")
    r = _pin_run(repo, pin)
    assert "PIN_OK" in r.stdout and "WARNING" not in r.stderr
    (repo / "x.txt").write_text("x"); _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "b")
    r = _pin_run(repo, pin)
    assert "PIN_OK" in r.stdout and "DESCENDANT" in r.stderr
    _git(repo, "checkout", "-q", "--orphan", "other"); _git(repo, "commit", "-q", "-m", "c", "--allow-empty")
    r = _pin_run(repo, pin)
    assert r.returncode == 7 and "PIN_OK" not in r.stdout


PINNED_STAGES = ("active_learning", "defect_migration", "demo_sector_transport", "generate_inputs", "higher_level_dry_runs", "offline_checks", "pka_spectra", "radiation_inputs")


def test_engine_pinned_stage_scripts_refuse_a_checkout_that_is_not_the_pin(tmp_path):
    repo = tmp_path / "eng"
    (repo / "src" / "matsim_agents").mkdir(parents=True)
    (repo / "src" / "matsim_agents" / "__init__.py").write_text("")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "a")
    pin = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "--orphan", "other"); _git(repo, "commit", "-q", "-m", "c", "--allow-empty")
    env = {**os.environ, "MATSIM_AGENTS_REPO": str(repo), "MATSIM_PY": sys.executable, "ENGINE_COMMIT": pin, "OUT": str(tmp_path / "out")}
    for name in PINNED_STAGES:
        src = (CAMP / "stages" / f"{name}.sh").read_text()
        assert re.search(r'source "\$\(dirname "\$\{BASH_SOURCE\[0\]\}"\)/_common\.sh"\nrequire_engine_pin\n', src), name
        r = subprocess.run(["bash", str(CAMP / "stages" / f"{name}.sh")], capture_output=True, text=True, env=env, cwd=tmp_path)
        assert r.returncode == 7, (name, r.returncode, r.stderr[-400:])


def test_demo_sector_stage_fails_with_exit_5_when_the_environments_are_missing(tmp_path):
    repo = tmp_path / "eng"
    (repo / "src" / "matsim_agents").mkdir(parents=True)
    (repo / "src" / "matsim_agents" / "__init__.py").write_text("")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "a")
    env = {**os.environ, "MATSIM_AGENTS_REPO": str(repo), "MATSIM_PY": sys.executable, "ENGINE_COMMIT": _git(repo, "rev-parse", "HEAD"), "OUTPUT_DIR": str(tmp_path / "out"),
           "HPC_BUILD_ROOT": str(tmp_path / "no-builds")}
    r = subprocess.run(["bash", str(CAMP / "stages" / "demo_sector_transport.sh")], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 5 and "CAD/DAGMC environment missing" in r.stdout, (r.returncode, r.stdout, r.stderr[-300:])


def test_radiation_inputs_requires_the_3d_sector_spectrum_unless_the_slab_is_requested():
    src = (CAMP / "stages" / "radiation_inputs.sh").read_text()
    gate = '[ "${RADIATION_SPECTRUM_MODEL:-sector}" != slab ]'
    assert src.index('[ -n "${SPECTRUM}" ]') < src.index('[ -f "${SECTOR_SPECTRUM}" ]') < src.index(gate) < src.index('[ -f "${OPENMC_ROOT}/activate.sh" ]')
    assert "exit 3" in src[src.index(gate):src.index('[ -f "${OPENMC_ROOT}/activate.sh" ]')]


def test_competing_phases_target_defaults_to_1024_sites(tmp_path):
    _require("ase")
    from ase.io import read

    alloy = CAMP / "config" / "alloy-sro-six-element-lux.yaml"
    target = tmp_path / "target.extxyz"
    result = subprocess.run([sys.executable, str(CAMP / "stages" / "build_competing_target.py"),
                             str(alloy), str(target)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    atoms = read(target)
    config = yaml.safe_load(alloy.read_text())
    expected = {element: round(fraction * 1024) for element, fraction in
                zip(config["species"], config["mc_composition"], strict=True)}
    assert len(atoms) == 1024
    assert dict(Counter(atoms.get_chemical_symbols())) == expected
    assert '"${CELLS:-8}"' in (CAMP / "stages" / "competing_phases.sh").read_text()


def test_competing_phases_target_realizes_off_grid_hypothesis(tmp_path):
    _require("ase")
    from ase.io import read

    config = yaml.safe_load((CAMP / "config" / "alloy-sro-six-element-lux.yaml").read_text())
    config["mc_composition"] = [0.594, 0.125, 0.094, 0.094, 0.031, 0.062]
    alloy = tmp_path / "alloy.yaml"
    alloy.write_text(yaml.safe_dump(config))
    target = tmp_path / "target.extxyz"
    result = subprocess.run([sys.executable, str(CAMP / "stages" / "build_competing_target.py"),
                             str(alloy), str(target)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    atoms = read(target)
    assert len(atoms) == 1024
    assert dict(Counter(atoms.get_chemical_symbols())) == {
        "W": 608, "Ta": 128, "Cr": 96, "V": 96, "Hf": 32, "Mo": 64,
    }


def test_qe_curvature_probe_keeps_complete_pairs_within_magnetic_budget():
    _require("numpy", "ase", "matsim_agents")
    from types import SimpleNamespace
    from unittest.mock import patch

    import numpy as np
    from ase import Atoms

    sys.path.insert(0, str(CAMP / "stages"))
    from phonon_al import curvature_report, probe_candidates

    atoms = Atoms("H54", positions=np.zeros((54, 3)))
    original = SimpleNamespace(candidate_id="parent", atoms=atoms, sampling_method="md", parent_id=None)
    from matsim_agents.workflows.active_learning.candidates import Candidate

    original = Candidate(candidate_id="parent", atoms=atoms)
    assert probe_candidates([original], remaining=2) == [original]
    with patch("phonon_al.expand_magnetic_states") as expand, patch("phonon_al.fit_states_to_budget") as fit:
        expand.side_effect = lambda trial, _: [SimpleNamespace(metadata={"magnetic_parent_candidate_id": c.candidate_id}) for c in trial]
        fit.side_effect = lambda expanded, _: expanded[:2]
        assert probe_candidates([original], remaining=3, magnetism=object()) == [original]
        fit.side_effect = lambda expanded, _: expanded
        selected = probe_candidates([original], remaining=3, magnetism=object())
    assert len(selected) == 3
    assert selected[1].atoms.positions[0, 0] == 0.01
    assert selected[2].atoms.positions[0, 0] == -0.01

    expanded = [SimpleNamespace(candidate_id=f"{c.candidate_id}-nonmagnetic", parent_id=c.parent_id,
                                sampling_method=c.sampling_method) for c in selected]
    results = [SimpleNamespace(converged=True, forces_eV_per_A=np.full((54, 3), force))
               for force in (0, -0.02, 0.02)]
    report = curvature_report(expanded, results)
    assert report["stiffness_eV_per_A2"] == 2.0 and report["stationary_reference"]
    assert curvature_report(expanded, results[:2] + [SimpleNamespace(converged=False, forces_eV_per_A=None)])["status"] == "incomplete"


def test_finetune_monitor_records_exit_and_preserves_failure(tmp_path):
    engine = tmp_path / "engine"
    job = engine / "deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh"
    sampler = engine / "deployments/common/qe_gpu_telemetry.py"
    job.parent.mkdir(parents=True)
    sampler.parent.mkdir(parents=True)
    job.write_text("#!/bin/bash\nexit \"${TEST_EXIT_CODE:-0}\"\n")
    sampler.write_text("import sys, time\nfrom pathlib import Path\n"
                       "Path(sys.argv[sys.argv.index('--output') + 1]).write_text("
                       "'sample=t1\\nGPU[0] : GPU use (%): 27\\n')\n"
                       "time.sleep(30)\n")
    for code in (0, 7):
        output = tmp_path / f"model-{code}"
        result = subprocess.run(["bash", str(CAMP / "stages/monitor_finetune.sh")],
                                env={**os.environ, "MATSIM_AGENTS_REPO": str(engine), "FT_OUT": str(output),
                                     "TEST_EXIT_CODE": str(code)}, capture_output=True, text=True)
        assert result.returncode == code, result.stderr
        records = list((output / "performance").glob("*.timing"))
        assert len(records) == 1 and records[0].read_text().split()[2] == str(code)


def test_performance_keeps_process_metrics_distinct(tmp_path):
    from campaign_agents.performance import collect

    seed = tmp_path / "radiation/demo-sector/seeds/seed-1.timing"
    summary = tmp_path / "radiation/demo-sector/seeds/seed-1/transport-summary.json"
    pka = tmp_path / "logs/spectra-pka-run.timing"
    kmc = tmp_path / "kmc/run.timing"
    training = tmp_path / "finetune-ensemble/models/performance/gpu-12-0.timing"
    gpu = training.with_suffix(".log")
    for path in (seed, summary, pka, kmc, training):
        path.parent.mkdir(parents=True, exist_ok=True)
    seed.write_text("100 112 0 /tmp/openmc.log\n")
    summary.write_text(json.dumps({"armour_nrt_dpa_per_s": 1.1e-7, "armour_nrt_dpa_per_fpy": 3.47}))
    pka.write_text("120 125 0 /tmp/pka.log\n")
    kmc.write_text("200 215 0 /tmp/kmc.log\n")
    training.write_text(f"130 220 0 {gpu}\n")
    gpu.write_text("sample=t1\nGPU[0] : GPU use (%): 27\nsample=t2\nGPU[0] : GPU use (%): 37\n")
    rows = {row["kind"]: row for row in collect(tmp_path)["records"]}
    assert rows["openmc_seed"]["wall_seconds"] == 12
    assert rows["openmc_seed"]["armour_nrt_dpa_per_fpy"] == 3.47
    assert rows["spectra_pka_run"]["wall_seconds"] == 5
    assert rows["kmc_process"]["step"] == "run" and rows["kmc_process"]["wall_seconds"] == 15
    assert rows["finetune_job"]["wall_seconds"] == 90
    assert rows["finetune_job"]["gpu"]["mean_gpu_use_percent"] == 32
    assert rows["finetune_job"]["gpu"]["samples"] == 2


def test_assembler_builds_bundle_from_synthetic_outputs(tmp_path):
    d = _host_dir(tmp_path)
    (d / "phonons.json").write_text(json.dumps({"n_atoms": 2, "n_imaginary": 0,
        "converged": True, "dynamically_stable": True, "force_constants_converged": True,
        "frequencies_THz": [0.0, 0.0, 0.0, 3.0, 4.0, 5.0]}))
    (d / "phonon-convergence.json").write_text(json.dumps({
        "passed": True, "composition": {"W": 1.0}, "specification": {"phase": "bcc"},
        "model": {"model_sha256": "test-model"}, "static_energy_eV_atom": -8,
        "thermodynamic_spectrum": {"frequencies_hz": [3e12, 4e12, 5e12], "normalization_atoms": 1},
    }))
    qualification = tmp_path / "mlip-qualification/model-qualification.json"
    qualification.parent.mkdir(parents=True)
    qualification.write_text(json.dumps({"model_sha256": "test-model"}))
    out = tmp_path / "bundle.json"
    subprocess.run([sys.executable, str(CAMP / "stages" / "assemble_ft_bundle.py"), str(tmp_path), str(out), "300,600"], check=True)
    b = json.loads(out.read_text())
    assert b["schema"] == "matsim_agents.finite_temperature_bundle.v1"
    assert len(b["entries"]) == 1 and b["entries"][0]["vibrational_frequencies_hz"] == [3e12, 4e12, 5e12]
    assert b["entries"][0]["temperature_K"] == 300.0   # one entry per element; the engine re-evaluates it at 300 and 600
    readiness = json.loads((tmp_path / "scientific-readiness.json").read_text())
    assert readiness["phase_stability_assessable"] is False


def test_assembler_refuses_imaginary_modes_instead_of_deleting_them(tmp_path):
    host = _host_dir(tmp_path)
    (host / "phonons.json").write_text(json.dumps({"n_atoms": 2, "n_imaginary": 1,
        "converged": True, "dynamically_stable": True, "force_constants_converged": True,
        "frequencies_THz": [0, 0, 0, -1, 4, 5]}))
    result = subprocess.run([sys.executable, str(CAMP / "stages/assemble_ft_bundle.py"),
                             str(tmp_path), str(tmp_path / "bundle.json")], capture_output=True, text=True)
    assert result.returncode != 0
    assert not (tmp_path / "bundle.json").exists()


def test_assembler_requires_numerical_convergence_evidence(tmp_path):
    test_assembler_builds_bundle_from_synthetic_outputs(tmp_path)
    (tmp_path / "host/W/phonon-convergence.json").unlink()
    result = subprocess.run([sys.executable, str(CAMP / "stages/assemble_ft_bundle.py"),
                             str(tmp_path), str(tmp_path / "missing.json")], capture_output=True, text=True)
    assert result.returncode != 0
    assert "no supercell/displacement/mesh convergence record" in result.stderr


def test_assembler_keeps_alloy_configurational_terms_out_of_elemental_comparisons(tmp_path):
    test_assembler_builds_bundle_from_synthetic_outputs(tmp_path)
    alloy = tmp_path / "alloy/out/alloy.json"
    alloy.parent.mkdir(parents=True)
    alloy.write_text(json.dumps({"finite_temperature_entries": [{"phase_id": "alloy-configurational-only"}]}))
    subprocess.run([sys.executable, str(CAMP / "stages/assemble_ft_bundle.py"),
                    str(tmp_path), str(tmp_path / "bundle.json")], check=True)
    bundle = json.loads((tmp_path / "bundle.json").read_text())
    assert all(entry["phase_id"] != "alloy-configurational-only" for entry in bundle["entries"])
    assert bundle["notes"]["alloy_configurational_diagnostics"]


def test_phonon_convergence_rejects_unstable_and_inconsistent_results():
    import importlib.util
    spec = importlib.util.spec_from_file_location("phonon_convergence", CAMP / "stages/phonon_convergence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    row = {"label": "reference", "min_frequency_THz": 0.1,
           "free_energy_eV_atom": [0.01, 0.02], "probe_frequencies_THz": [1, 2]}
    assert not module.compare([row, dict(row, label="matched")], 0.001, 0.1)
    assert module.compare([dict(row, min_frequency_THz=-1, free_energy_eV_atom=[])], 0.001, 0.1)
    assert module.compare([row, dict(row, free_energy_eV_atom=[0.1, 0.2])], 0.001, 0.1)


def test_every_mlip_stage_requires_the_qualified_model():
    camp = (CAMP / "campaign.yaml").read_text()
    gate = camp.split("- id: mlip_qualification")[1].split("\n  - id:")[0]
    for stage in ("host_properties", "alloy_sro_mc", "cascades", "defect_neb_mlip", "cascade_tde"):
        assert stage in gate.split("required_for_next:")[1].split("\n")[0], stage
        text = (CAMP / "stages" / f"{stage}.sh").read_text()
        assert "\nrequire_qualified_model" in text, stage
    helper = (CAMP / "stages" / "_common.sh").read_text().split("require_qualified_model()")[1]
    assert "SKIP" not in helper.upper().replace("SKIPPED", "")


def _model_gate_run(tmp_path, body, env_extra=None, current=None):
    """Run `body` after sourcing _common.sh against a stub engine whose verify accepts only a logdir named good."""
    repo = tmp_path / "eng"
    (repo / "src" / "matsim_agents").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "matsim_agents" / "__init__.py").write_text("")
    diag = repo / "scripts" / "diagnostics"
    diag.mkdir(parents=True, exist_ok=True)
    (diag / "mlip_qualify.py").write_text(
        "import sys, yaml\n"
        "cfg = yaml.safe_load(open(sys.argv[sys.argv.index('--mlip-config') + 1]))\n"
        "sys.exit(0 if cfg['mlip']['logdir'].endswith('/good') else 1)\n")
    for n in ("good", "other"):
        (tmp_path / "models" / n).mkdir(parents=True, exist_ok=True)
    out = tmp_path / "out"
    (out / "mlip-qualification").mkdir(parents=True, exist_ok=True)
    (out / "mlip-qualification" / "model-qualification.json").write_text(
        '{"checks": [{"name": "W vacancy migration", "passed": true}]}')
    (out / "mlip-qualification" / "mlip-eval.yaml").write_text(f"mlip:\n  logdir: {tmp_path}/models/good\n")
    if current:
        (out / "current-model.env").write_text(f"export MATSIM_HYDRAGNN_LOGDIR={tmp_path}/models/{current}\nexport MATSIM_HYDRAGNN_CHECKPOINT=ft_model.pk\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("MATSIM_")}
    env.update({"MATSIM_AGENTS_REPO": str(repo), "MATSIM_PY": sys.executable, "OUTPUT_DIR": str(out), **(env_extra or {})})
    return subprocess.run(["bash", "-c", f"source {CAMP}/stages/_common.sh; {body}"], capture_output=True, text=True, env=env, cwd=tmp_path)


def test_current_model_env_overrides_the_environment_unless_qualifying_a_candidate(tmp_path):
    other = {"MATSIM_HYDRAGNN_LOGDIR": str(tmp_path / "models" / "other")}
    r = _model_gate_run(tmp_path, 'echo "LOGDIR=${MATSIM_HYDRAGNN_LOGDIR}"', other, current="good")
    assert f"LOGDIR={tmp_path}/models/good" in r.stdout and "ignored; using the qualified model" in r.stderr
    r = _model_gate_run(tmp_path, 'echo "LOGDIR=${MATSIM_HYDRAGNN_LOGDIR}"', {**other, "MATSIM_QUALIFYING_CANDIDATE": "1"}, current="good")
    assert f"LOGDIR={tmp_path}/models/other" in r.stdout and "ignored" not in r.stderr


def test_stages_run_the_model_that_was_qualified_not_a_stale_one(tmp_path):
    run = {"RUN": "1", "ALLOW_UNQUALIFIED_MLIP": "0"}
    assert _model_gate_run(tmp_path, "require_qualified_model", run, current="good").returncode == 0
    r = _model_gate_run(tmp_path, "require_qualified_model", run, current="other")
    assert r.returncode == 8 and "not the qualified one" in r.stderr
    r = _model_gate_run(tmp_path, "require_qualified_model", {**run, "MATSIM_HYDRAGNN_LOGDIR": str(tmp_path / "models" / "other")})
    assert r.returncode == 8


def test_active_learning_requires_pre_reserved_cycle_budget_and_reports_missing_inputs(tmp_path):
    text = (CAMP / "stages" / "active_learning.sh").read_text()
    gate = text.split('if [[ "${AL_RUN:-0}" != 1 ]]; then')[1].split("fi", 1)[1]
    assert 'BUDGET_RESERVED:-0' in gate
    assert 'BUDGET_NODE_HOURS:-0' in gate and ">= 1300" in gate
    assert gate.index("BUDGET_RESERVED") < gate.index("active-learning run")


def test_defect_migration_dispatch_requires_signed_resources_and_fits_the_cap(tmp_path):
    repo = tmp_path / "eng"
    (repo / "src" / "matsim_agents").mkdir(parents=True)
    (repo / "src" / "matsim_agents" / "__init__.py").write_text("")
    _git(repo, "init", "-q"); _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "stub")
    (repo / "examples" / "fusion_bcc_1024").mkdir(parents=True)
    (repo / "examples" / "fusion_bcc_1024" / "campaign.yaml").write_text(yaml.safe_dump({
        "campaign_id": "w-cr", "parent_supercell": {
            "lattice": "bcc", "conventional_repeats": [8, 8, 8], "expected_parent_atoms": 1024, "lattice_parameter": 3.16,
            "ordering": "random", "seed": 1, "composition": {"W": 896, "Cr": 128}}}))
    env = {**os.environ, "MATSIM_AGENTS_REPO": str(repo), "MATSIM_PY": sys.executable,
           "ENGINE_COMMIT": _git(repo, "rev-parse", "HEAD"), "OUTPUT_DIR": str(tmp_path / "out"),
           "MATSIM_PSEUDO_DIR": str(tmp_path / "pseudo"), "DISPATCH": "1", "ACCOUNT": "lrn130",
           "BUDGET_NODE_HOURS": "84", "NEB_NODES": "4", "NEB_WALLTIME": "06:00:00",
           "BUDGET_RESERVED": "1", "ALLOY_COMPOSITION_JSON": '{"W": 0.875, "Cr": 0.125}'}
    env.pop("AI4S_ENGINE_WORKFLOW_CONFIG", None)
    script = str(CAMP / "stages" / "defect_migration.sh")
    r = subprocess.run(["bash", script], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode != 0 and "relax_nodes in the signed migration approval" in r.stderr
    tight = {**env, "RELAX_NODES": "1", "RELAX_WALLTIME": "04:00:00", "BUDGET_NODE_HOURS": "83"}
    r = subprocess.run(["bash", script], capture_output=True, text=True, env=tight, cwd=tmp_path)
    assert r.returncode == 5 and "exceeding signed cap 83" in r.stderr
    text = (CAMP / "stages" / "defect_migration.sh").read_text()
    assert "--dependency" not in text and 'submit-neb.cmd' in text


def test_defect_migration_uses_the_branch_composition_and_drops_spin_states_without_cr(tmp_path):
    text = (CAMP / "stages" / "defect_migration.sh").read_text()
    counts_py = text.split("PARENT_COUNTS=\"$(\"${MATSIM_PY}\" - <<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    for comp, expected in (({"W": 0.9, "Ta": 0.1}, {"Ta": 2, "W": 14}),
                           ({"Cr": 0.04, "Ti": 0.04, "V": 0.92}, {"Cr": 1, "Ti": 1, "V": 14})):
        r = subprocess.run([sys.executable, "-c", counts_py], capture_output=True, text=True,
                           env={**os.environ, "ALLOY_COMPOSITION_JSON": json.dumps(comp)})
        got = dict(item.split(": ") for item in r.stdout.strip().strip("{}").split(", "))
        assert {k: int(v) for k, v in got.items()} == expected
    assert 'MAGNETIC_STATES=(nonmagnetic)' in text and '" Cr "' in text


def test_al_seed_generator_makes_selected_tier_and_composition(tmp_path):
    import subprocess

    # The engine venv of a sibling checkout when there is one, else the interpreter running the tests (it needs matsim_agents deps).
    sibling = ROOT.parent / "matsim-agents" / ".venv" / "bin" / "python"
    python = sibling if sibling.is_file() else Path(sys.executable)
    if subprocess.run([str(python), "-c", "import ase"], capture_output=True).returncode != 0:
        raise unittest.SkipTest("ase not installed for the chosen interpreter")
    selection = tmp_path / "selection.json"
    selection.write_text('{"tier_sites":54,"temperature_K":1000}')
    output = tmp_path / "seeds"
    r = subprocess.run([str(python), str(CAMP / "stages" / "prepare_al_seeds.py"), str(CAMP),
                        str(output), str(selection)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    record = json.loads((output / "seeds-t54.json").read_text())
    assert record["realized_counts"] == {"W": 34, "Ta": 7, "Cr": 3, "V": 5, "Hf": 2, "Mo": 3}
    assert record["temperature_K"] == 1000 and record["n_structures"] == 3


def test_branch_composition_reaches_alloy_openmc_and_dft_configs(tmp_path):
    _require("ase")
    comp = {"W": 0.594, "Ta": 0.125, "Cr": 0.094, "V": 0.094, "Hf": 0.031, "Mo": 0.062}
    env = {**os.environ, "OUTPUT_DIR": str(tmp_path), "MATSIM_AGENTS_REPO": str(tmp_path), "MATSIM_PY": sys.executable,
           "ALLOY_COMPOSITION_JSON": json.dumps(comp)}
    env.pop("RADIATION_SPECTRUM_MODEL", None)
    env.pop("AI4S_ENGINE_WORKFLOW_CONFIG", None)
    # The deployment copy config/campaign-lux.yaml is deleted: the branch parent cell derives from the engine's own campaign file.
    (tmp_path / "examples" / "fusion_bcc_1024").mkdir(parents=True)
    (tmp_path / "examples" / "fusion_bcc_1024" / "campaign.yaml").write_text(yaml.safe_dump({
        "campaign_id": "wtacrvhfmo-1024",
        "magnetism": {"elements": {"Cr": {"moment_muB": 1.0, "qe_starting_magnetization": 0.1}}},
        "parent_supercell": {"lattice": "bcc", "conventional_repeats": [8, 8, 8], "expected_parent_atoms": 1024, "lattice_parameter": 3.16,
                             "ordering": "random", "seed": 1, "composition": {"W": 640, "Ta": 128, "Cr": 64, "V": 96, "Hf": 32, "Mo": 64}}}))
    r = subprocess.run(["bash", "-c", f"source {CAMP}/stages/_common.sh; echo \"model=${{RADIATION_SPECTRUM_MODEL:-sector}}\""],
                       capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().endswith("model=sector")
    d = tmp_path / "alloy-config"
    sector = json.loads((d / "armour.json").read_text())
    assert abs(sum(sector["composition"].values()) - 1) < 1e-9 and sector["density_g_cm3"] > 0
    workflow = yaml.safe_load((d / "campaign-lux.yaml").read_text())
    assert set(workflow["magnetism"]["elements"]) == {"Cr"}
    for composition in ({"W": 0.98, "Ta": 0.02}, {"W": 1.0}):
        result = subprocess.run(["bash", "-c", f"source {CAMP}/stages/_common.sh"],
                                capture_output=True, text=True, cwd=tmp_path,
                                env={**env, "ALLOY_COMPOSITION_JSON": json.dumps(composition)})
        assert result.returncode == 0, result.stderr
        workflow = yaml.safe_load((d / "campaign-lux.yaml").read_text())
        assert workflow["magnetism"] is None
        assert set(workflow["parent_supercell"]["composition"]) == set(composition)
    result = subprocess.run(["bash", "-c", f"source {CAMP}/stages/_common.sh"],
                            capture_output=True, text=True, cwd=tmp_path, env=env)
    assert result.returncode == 0, result.stderr
    stage = (CAMP / "stages" / "demo_sector_transport.sh").read_text()
    assert '"${ARMOUR[@]}"' in stage and "--armour-composition" in stage
    assert '-z "${ALLOY_COMPOSITION_JSON:-}"' in (CAMP / "stages" / "radiation_inputs.sh").read_text()
    alloy = yaml.safe_load((d / "alloy-sro-six-element.yaml").read_text())
    armour = yaml.safe_load((d / "radiation-transport.yaml").read_text())["model"]["layers"][0]["components"][0]["composition"]
    parent = yaml.safe_load((d / "campaign-lux.yaml").read_text())["parent_supercell"]["composition"]
    mc = dict(zip(alloy["species"], alloy["mc_composition"]))
    assert sum(parent.values()) == 1024 and parent["Cr"] == 96
    for e in alloy["species"]:
        assert abs(mc[e] - armour[e]) < 1e-12 and abs(mc[e] - parent[e] / 1024) < 1e-12
    from ase.io import read

    target = tmp_path / "target.extxyz"
    built = subprocess.run([sys.executable, str(CAMP / "stages" / "build_competing_target.py"),
                            str(d / "alloy-sro-six-element.yaml"), str(target)],
                           capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    assert dict(Counter(read(target).get_chemical_symbols())) == parent


def test_active_learning_fanout_is_a_pyramid_and_rejects_inverted_splits():
    _require("ase")
    sys.path.insert(0, str(CAMP / "stages"))
    import active_learning_fanout as fanout

    campaign = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    alloy = yaml.safe_load((CAMP / "config" / "alloy-sro-six-element-lux.yaml").read_text())
    plan = fanout.build_plan(campaign, alloy)
    tiers = sorted(int(t) for t in plan["structures_per_tier"])
    for key in ("structures_per_tier", "dft_labels_per_tier"):
        counts = [plan[key][str(t)] for t in tiers]
        assert counts == sorted(counts, reverse=True) and counts[-1] > 0, key
    assert plan["structure_count"] == 20 * 167 * 10
    bad = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    bad["active_learning"]["structures_per_tier"] = {"54": 1, "128": 1, "250": 2, "432": 3, "1024": 3}
    try:
        fanout.build_plan(bad, alloy)
    except ValueError as exc:
        assert "pyramid" in str(exc)
    else:
        raise AssertionError("an inverted split was accepted")


def test_active_learning_fanout_assigns_hypotheses_and_generates_composition_seeds(tmp_path):
    _require("ase")
    from ase.io import read

    helper = CAMP / "stages" / "active_learning_fanout.py"
    campaign = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    campaign["active_learning"].update({
        "temperature_sweep": {"minimum_C": 1000, "maximum_C": 1000, "replicas": 1},
        "agents_per_temperature": 2,
        "structures_per_agent": 5,
        "structure_tiers": [54],
        "structures_per_tier": {54: 5},
        "dft_labels_per_tier": {54: 20},
    })
    alloy = yaml.safe_load((CAMP / "config" / "alloy-sro-six-element-lux.yaml").read_text())
    hypotheses = [
        {"hypothesis_id": "H00", "composition": dict(zip(alloy["species"], [0.60, 0.13, 0.07, 0.10, 0.04, 0.06])),
         "rationale": "Cr-enriched magnetic contrast", "pillars": ["P1", "P11"], "pillars_sha256": "0" * 64},
        {"hypothesis_id": "H01", "composition": dict(zip(alloy["species"], [0.65, 0.11, 0.05, 0.10, 0.03, 0.06])),
         "rationale": "Ta-shifted control", "pillars": ["P1", "P11"], "pillars_sha256": "1" * 64},
    ]
    sys.path.insert(0, str(CAMP / "stages"))
    import active_learning_fanout as fanout

    plan = fanout.build_plan(campaign, alloy, hypotheses)
    assert plan["temperature_count"] == 1
    assert plan["agents_per_temperature"] == 2
    assert plan["structure_count"] == 10
    assert [shard["composition_hypothesis"]["hypothesis_id"] for shard in plan["shards"]] == ["H00", "H01"]
    fanout.generate({**plan, "composition_hypotheses": hypotheses}, tmp_path, alloy)
    assert not (tmp_path / "temperatures").exists()  # nothing is built offline
    cfg = fanout.prepare_tier(plan, tmp_path, alloy, "T00-A000", 54, 1)
    manifest = json.loads((tmp_path / "temperatures/T00/agents/A000/tier-54/seeds/cycle-001/seed-manifest.json").read_text())
    frame = read(manifest["seed_paths"][0])
    assert len(frame) == 54
    assert all(moment == (1.4 if symbol == "Cr" else 0.0)
               for symbol, moment in zip(frame.get_chemical_symbols(), frame.get_initial_magnetic_moments()))
    hypothesis_info = json.loads(frame.info["composition_hypothesis_json"])
    assert hypothesis_info["hypothesis_id"] == "H00"
    assert cfg == tmp_path / "temperatures/T00/agents/A000/tier-54/al-run.yaml" and cfg.is_file()
    fanout.prepare_tier(plan, tmp_path, alloy, "T00-A000", 54, 2)
    second = json.loads((tmp_path / "temperatures/T00/agents/A000/tier-54/seeds/cycle-002/seed-manifest.json").read_text())
    assert read(second["seed_paths"][0]).get_chemical_symbols() != frame.get_chemical_symbols()


def test_explore_pilots_run_md_on_one_node_and_leave_labels_for_dft_pilots(tmp_path):
    _require("ase")
    sys.path.insert(0, str(CAMP / "stages"))
    import active_learning_fanout as fanout

    campaign = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    stage = next(s for s in campaign["stages"] if s["id"] == "active_learning")
    pools = fanout.pilot_pools(campaign, stage["node_hours"])
    assert [(t, n, r) for t, _, n, _, r in pools] == [(54, 1, "explore"), (54, 4, "dft"), (128, 1, "full")]
    assert sum(p for _, p, _, _, _ in pools) * 20 == 180
    alloy = yaml.safe_load((CAMP / "config" / "alloy-sro-six-element-lux.yaml").read_text())
    campaign["active_learning"].update({"temperature_sweep": {"minimum_C": 1000, "maximum_C": 1000, "replicas": 1},
                                        "agents_per_temperature": 1})
    plan = fanout.build_plan(campaign, alloy)
    full = yaml.safe_load(fanout.prepare_tier(plan, tmp_path, alloy, "T00-A000", 54, 1).read_text())
    explore = yaml.safe_load(fanout.prepare_tier(plan, tmp_path, alloy, "T00-A000", 54, 1, explore=True).read_text())
    assert full["resources"]["pools"]["dft"]["nodes_per_job"] == 4
    assert explore["resources"]["pools"]["dft"]["nodes_per_job"] == 1
    assert explore["dft"]["qe"]["warm_start"] == {"enabled": False}
    assert {k: v for k, v in explore["dft"]["qe"].items() if k != "warm_start"} == \
        {k: v for k, v in full["dft"]["qe"].items() if k != "warm_start"}
    fan = (CAMP / "stages" / "active_learning_fanout.sh").read_text()
    assert 'export SLURM_JOB_END_TIME="$(date +%s)"' in fan and 'touch "${needs_dft}"' in fan
    assert '[[ "${role}" != dft || -f "${needs_dft}" ]] || continue' in fan
    assert 'mv "${claim}" "${handoff}"' in fan and "AL_DFT_PILOT_IDLE_SEC:-5400" in fan


def test_each_tier_runs_pw_x_with_its_measured_shape(tmp_path):
    _require("ase")
    sys.path.insert(0, str(CAMP / "stages"))
    import active_learning_fanout as fanout

    campaign = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    alloy = yaml.safe_load((CAMP / "config" / "alloy-sro-six-element-lux.yaml").read_text())
    campaign["active_learning"].update({"temperature_sweep": {"minimum_C": 1000, "maximum_C": 1000, "replicas": 1},
                                        "agents_per_temperature": 1})
    plan = fanout.build_plan(campaign, alloy)
    shapes = {t["tier_sites"]: (t["nodes"], t.get("ranks_per_node"), t.get("npool")) for t in plan["shards"][0]["tiers"]}
    assert shapes == {54: (4, 8, 32), 128: (1, 8, 8), 250: (2, 4, 4), 432: (2, 4, 2), 1024: (8, None, None)}
    (tmp_path / "fanout-plan.json").write_text(json.dumps(plan))
    for tier, (nodes, rpn, npool) in shapes.items():
        assert fanout.tier_npool(plan, "T00-A000", tier) == npool
        if npool is None:
            continue
        cfg = yaml.safe_load(fanout.prepare_tier(plan, tmp_path, alloy, "T00-A000", tier, 1).read_text())
        assert (cfg["resources"]["pools"]["dft"]["nodes_per_job"], cfg["resources"]["pools"]["dft"]["devices"]) == (nodes, rpn)
    fan = (CAMP / "stages" / "active_learning_fanout.sh").read_text()
    assert '--npool "${temp_key}-${agent_key}" "${AL_TIER}"' in fan and 'export MATSIM_DFT_NPOOL="${npool}"' in fan
    bad = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    bad["active_learning"]["pilots"]["per_tier"]["432"]["npool"] = 3
    try:
        fanout.pilot_pools(bad, 1e6)
    except ValueError as exc:
        assert "must divide 8 ranks" in str(exc)
    else:
        raise AssertionError("an npool that does not divide the ranks was accepted")


def test_qualification_publishes_current_model_only_after_the_record_passes():
    text = (CAMP / "stages" / "mlip_qualification.sh").read_text()
    assert "MATSIM_QUALIFYING_CANDIDATE=1" in text
    assert text.index('"${record_cmd[@]}" 2>&1') < text.index("${CURRENT_MODEL_ENV}.tmp")


def test_relaxed_defect_catalog_requires_the_qualified_model():
    text = (CAMP / "stages" / "defect_catalog.sh").read_text()
    relax = text.split('if [[ "${RELAX:-0}" == 1 ]]; then')[1].split("\nfi")[0]
    assert "RUN=1 require_qualified_model" in relax


def test_defect_catalog_keeps_the_bubbles_block_of_the_pinned_engine():
    text = (CAMP / "stages" / "defect_catalog.sh").read_text()
    assert "bubbles:/d" not in text  # the pre-#164 fallback was removed: the pin (d48ea6a5) contains engine #164
    assert "bubbles:" in (CAMP / "config" / "defect-catalog-lux.yaml").read_text()


def test_declared_blocked_stages_are_exactly_those_that_cannot_run_without_new_inputs():
    import yaml

    stages = yaml.safe_load((CAMP / "campaign.yaml").read_text())["stages"]
    blocked = {s["id"]: s["blocked"] for s in stages if s.get("blocked")}
    # Max's campaign declares no `blocked:` stage; ours: ood_committee (inputs undecided). The standalone 128-atom k-point test and the 1,024-atom SCF
    # are not stages (removed 2026-12-15, as in Max's tree): their launchers are hand-run.
    assert set(blocked) == {"ood_committee"}
    assert blocked["ood_committee"].startswith("2026-12-07")  # dated evidence, removed when the inputs exist
    assert "dft_128atom_test" not in _stages() and "dft_1024_scf" not in _stages()


def test_generate_inputs_defaults_the_scf_profile_from_campaign_yaml():
    import yaml

    text = (CAMP / "stages" / "generate_inputs.sh").read_text()
    assert "AI4S_SCF_PROFILE" in text and "scf_profile" in text
    assert text.index("export AI4S_SCF_PROFILE") < text.index('launchers/prepare-walloy-lux.sh" full')
    assert yaml.safe_load((CAMP / "campaign.yaml").read_text())["engine"]["scf_profile"]


def test_dft_validation_is_gated_on_the_dft_flag():
    import yaml

    doc = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    stage = next(s for s in doc["stages"] if s["id"] == "dft_validation")
    assert stage["requires_flag"] == "resources.dft.enabled"


def test_new_check_stages_declared_and_use_the_model_record():
    stages = _stages()
    for sid in ("md_thermal_expansion", "ood_committee", "cascade_tde"):
        assert stages[sid]["uses"] == ["mlip"]
        script = ROOT / stages[sid]["script"]
        assert script.stat().st_mode & 0o111
        assert "\nrequire_qualified_model" in script.read_text()
    assert "provenance.json" in (CAMP / "stages" / "cascades.sh").read_text()


def test_finite_temperature_exits_3_when_only_the_host_plan_exists(tmp_path):
    # the host_properties PLAN creates host/ (and host/<el>.yaml) but no results: documented exit 3, not 1
    (tmp_path / "host").mkdir()
    (tmp_path / "host" / "W.yaml").write_text("plan: only\n")
    env = {**os.environ, "OUTPUT_DIR": str(tmp_path), "ENGINE_PIN_CHECK": "skip", "MATSIM_AGENTS_REPO": str(tmp_path), "MATSIM_PY": sys.executable}
    r = subprocess.run(["bash", str(CAMP / "stages" / "finite_temperature.sh")], env=env, capture_output=True, text=True)
    assert r.returncode == 3, (r.returncode, r.stdout, r.stderr)
    assert "no host_properties result" in r.stdout


def test_finite_temperature_guard_passes_with_a_result_artifact(tmp_path):
    (tmp_path / "host" / "W").mkdir(parents=True)
    (tmp_path / "host" / "W" / "equilibrium.json").write_text("{}")
    env = {**os.environ, "OUTPUT_DIR": str(tmp_path), "ENGINE_PIN_CHECK": "skip", "MATSIM_AGENTS_REPO": str(tmp_path), "MATSIM_PY": sys.executable}
    r = subprocess.run(["bash", str(CAMP / "stages" / "finite_temperature.sh")], env=env, capture_output=True, text=True)
    assert "no host_properties result" not in r.stdout  # passed the guard (later steps may fail on the empty fixture)


def test_cascades_preview_writes_its_run_record_under_the_output_dir_not_the_engine_checkout():
    text = (CAMP / "stages" / "cascades.sh").read_text()
    runs = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("matsim_agents run ")]
    assert runs and all('"${run_args[@]}"' in ln for ln in runs)
    assert 'run_args=(--runs-dir "${OUTPUT_DIR}/cascades")' in text


def _start_model_run(tmp_path, model_dir):
    env = dict(os.environ, MATSIM_AGENTS_REPO=str(tmp_path), MATSIM_PY=sys.executable, OUTPUT_DIR=str(tmp_path / "out"))
    body = f"source {CAMP}/stages/_common.sh; STARTING_MODEL_SHA256=(\"{model_dir}:$(sha256sum {model_dir}/ft_model.pk.ref | cut -d' ' -f1)\"); require_start_model {model_dir}"
    return subprocess.run(["bash", "-c", body], capture_output=True, text=True, env=env, cwd=tmp_path)


def test_recorded_starting_model_is_checksum_verified(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "ft_model.pk").write_bytes(b"weights")
    (model / "ft_model.pk.ref").write_bytes(b"weights")
    r = _start_model_run(tmp_path, model)
    assert r.returncode == 0 and "verified" in r.stdout, r.stderr
    (model / "ft_model.pk").write_bytes(b"edited")
    r = _start_model_run(tmp_path, model)
    assert r.returncode == 8 and "FAIL: starting model" in r.stderr


def test_campaign_starting_model_inputs_match_the_recorded_checksums():
    camp = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    common = (CAMP / "stages" / "_common.sh").read_text()
    for name in ("FT_INIT",):
        default = camp["inputs"][name]["default"]
        assert f'"{default}:' in common, name
    assert "clean seed 1" in camp["inputs"]["FT_INIT"]["description"]


def test_active_learning_budget_gate_accepts_an_approval_larger_than_one_cycle(tmp_path):
    import subprocess

    text = (CAMP / "stages" / "active_learning.sh").read_text()
    line = next(x for x in text.splitlines() if x.startswith("if [[ \"${BUDGET_RESERVED:-0}\" != 1 ]]"))
    probe = line + " echo blocked; else echo ok; fi"
    run = lambda h: subprocess.run(["bash", "-c", probe], env={"BUDGET_RESERVED": "1", "BUDGET_NODE_HOURS": h,
                                                                "PATH": "/usr/bin:/bin"},
                                   capture_output=True, text=True).stdout.strip()
    assert [run(h) for h in ("1300", "2500.5", "1299", "")] == ["ok", "ok", "blocked", "blocked"]


def test_pilot_pools_match_the_active_learning_reservation():
    _require("ase")
    sys.path.insert(0, str(CAMP / "stages"))
    import active_learning_fanout as fanout

    campaign = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    declared = next(s["node_hours"] for s in campaign["stages"] if s["id"] == "active_learning")
    pools = fanout.pilot_pools(campaign, declared)
    assert sum(p * n * m / 60 for _, p, n, m, _ in pools) == declared
    assert all(pool[3] <= 1440 for pool in pools)
    try:
        fanout.pilot_pools(campaign, declared - 1)
    except ValueError as exc:
        assert f"only {declared - 1:g}" in str(exc)
    else:
        raise AssertionError("a pool larger than the reservation was accepted")
    bad = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    bad["active_learning"]["pilots"]["per_tier"]["54"]["minutes"] = 1440
    try:
        fanout.pilot_pools(bad, 10000)
    except ValueError as exc:
        assert f"declares {declared:g}" in str(exc)
    else:
        raise AssertionError("pools that disagree with the stage node_hours were accepted")


def test_campaign_fits_the_budget_with_every_branch_running_its_own_al():
    campaign = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    al = campaign["active_learning"]
    stages = {s["id"]: s for s in campaign["stages"]}
    assert "full_al_branches" not in al and "label_source" not in al
    per_branch = sum(float(s.get("node_hours") or 0) for s in stages.values() if not s.get("outside_envelope"))
    branches, cycles = int(al["hypotheses_per_cycle"]), int(al["max_hypothesis_cycles"])
    assert cycles * branches * per_branch <= float(campaign["budget"]["max_node_hours"])
    assert cycles * branches * float(stages["active_learning"]["node_hours"]) <= 16000  # envelope per_scope cap


def test_coordinator_execute_flags_reach_the_fanout_and_hpo():
    fan = (CAMP / "stages" / "active_learning_fanout.sh").read_text()
    assert '"${AL_RUN:-0}" == 1 ]] && MODE=submit' in fan
    assert "--pilot-pools" in fan and "AL_PILOTS" not in fan
    hpo_sh = (CAMP / "stages" / "hpo.sh").read_text()
    assert '"${RUN:-0}" != 1 ]] && HPO_MODE=plan' in hpo_sh


def test_driver_stops_instead_of_requeueing_forever():
    drv = (CAMP / "deployments-lux" / "run-hypotheses-driver.sh").read_text()
    assert "hypotheses-status" in drv and "DRIVER_MAX_REQUEUES" in drv and "DRIVER_IDLE_TICKS" in drv
    assert "matsim-agents-pin-" in drv and 'rev-parse HEAD' in drv
    assert "--no-llm" in drv and "SLURM_JOB_ID:-" in drv  # login-node driver; no LLM from compute nodes
    assert "== 10" not in drv and "latest == 3" not in drv


def test_collected_labels_are_accepted_by_the_engine_builder(tmp_path):
    _require("ase")
    import importlib.util

    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    sys.path.insert(0, str(CAMP / "stages"))
    import active_learning_fanout as fanout

    run = tmp_path / "temperatures" / "T00" / "agents" / "A00" / "tier-54" / "run"
    run.mkdir(parents=True)
    atoms = Atoms("W2", positions=[[0, 0, 0], [1.6, 1.6, 1.6]], cell=[3.2] * 3, pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=[[0, 0, 0]] * 2)
    write(run / "dataset.extxyz", [atoms, atoms], format="extxyz")
    plan = {"shards": [{"shard_id": "T00-A000", "tiers": [{"tier_sites": 54, "run_dir": str(run.relative_to(tmp_path))}]}]}
    result = fanout.collect_labels(plan, tmp_path, tmp_path / "al-labels")
    assert result["frames"] == 2
    engine = os.environ.get("MATSIM_AGENTS_REPO")
    builder = Path(engine or "") / "scripts" / "datasets" / "finetune_training_set.py"
    if not builder.is_file():
        raise unittest.SkipTest("MATSIM_AGENTS_REPO not set")
    spec = importlib.util.spec_from_file_location("fts", builder)
    fts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fts)
    frames = fts.load_rounds([(tmp_path / "al-labels" / "labelled.extxyz", tmp_path / "al-labels" / "manifest.json")])
    assert len(frames) == 2


def _run_pilot_claims(tmp_path, stale_s, retries, prepare):
    import subprocess

    fan = tmp_path / "fanout"
    (fan / "claims").mkdir(parents=True)
    (fan / "fanout-plan.json").write_text(json.dumps({"shards": [{}, {}], "agents_per_temperature": 10}))
    prepare(fan)
    text = (CAMP / "stages" / "active_learning_fanout.sh").read_text()
    body = text.split("  pilot)\n", 1)[1].split("\n    ;;\n", 1)[0]
    worker = tmp_path / "worker.sh"
    worker.write_text("#!/usr/bin/env bash\nexit 0\n")
    worker.chmod(0o755)
    script = tmp_path / "pilot.sh"
    script.write_text("#!/usr/bin/env bash\nset -uo pipefail\nBASH_SOURCE_OVERRIDE=1\n"
                      + body.replace('"${BASH_SOURCE[0]}"', f'"{worker}"').replace("sleep 300", "sleep 3600") + "\n")
    env = {"PATH": "/usr/bin:/bin", "AL_TIER": "54", "AL_FANOUT_DIR": str(fan), "MATSIM_PY": sys.executable,
           "AL_CLAIM_STALE_S": str(stale_s), "AL_SHARD_RETRIES": str(retries)}
    subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=60)
    return fan


def test_pilot_reclaims_stale_shards_and_marks_done(tmp_path):
    def stale(fan):
        claim = fan / "claims" / "t54-1"
        claim.mkdir()
        (claim / "heartbeat").touch()
        os.utime(claim / "heartbeat", (0, 0))
        (claim / "attempts").write_text("1\n")

    fan = _run_pilot_claims(tmp_path, stale_s=60, retries=1, prepare=stale)
    assert (fan / "claims" / "t54-0" / "done").is_file()
    assert (fan / "claims" / "t54-1" / "done").is_file()


def test_pilot_skips_live_claims_and_exhausted_retries(tmp_path):
    def live(fan):
        for i, attempts in ((0, "1"), (1, "2")):
            claim = fan / "claims" / f"t54-{i}"
            claim.mkdir()
            (claim / "attempts").write_text(attempts + "\n")
            (claim / "heartbeat").touch()
            if i == 1:
                os.utime(claim / "heartbeat", (0, 0))

    fan = _run_pilot_claims(tmp_path, stale_s=60, retries=1, prepare=live)
    assert not (fan / "claims" / "t54-0" / "done").exists()
    assert not (fan / "claims" / "t54-1" / "done").exists()


def test_session_claims_block_other_owners(tmp_path):
    import subprocess

    sh = Path(__file__).resolve().parents[3] / "tools" / "hpc" / "session_claim.sh"
    env = {"PATH": "/usr/bin:/bin", "SESSION_CLAIMS_DIR": str(tmp_path / "claims")}
    target = tmp_path / "file.yaml"
    run = lambda *a: subprocess.run(["bash", str(sh), *a], env=env, capture_output=True, text=True)
    assert run("claim", "agent-a", str(target)).returncode == 0
    assert run("claim", "agent-b", str(target)).returncode == 1
    assert "agent-a" in run("check", str(target)).stdout
    assert run("release", "agent-a", str(target)).returncode == 0
    assert run("check", str(target)).returncode == 0


def _sh(*args, env=None):
    import subprocess
    return subprocess.run(["bash", *map(str, args)], capture_output=True, text=True, timeout=60,
                          env={"PATH": "/usr/bin:/bin", **(env or {})})


def test_session_claim_expires_and_never_reports_a_missing_claim(tmp_path):
    sh = Path(__file__).resolve().parents[3] / "tools" / "hpc" / "session_claim.sh"
    env = {"SESSION_CLAIMS_DIR": str(tmp_path / "claims")}
    target = tmp_path / "wt"
    assert _sh(sh, "check", target, env=env).returncode == 0
    assert _sh(sh, "claim", "driver-1", target, "--hours", "0", env=env).returncode == 0
    assert _sh(sh, "claim", "driver-2", target, env=env).returncode == 0  # expired claim is replaced
    r = _sh(sh, "claim", "driver-3", target, env=env)
    assert r.returncode == 1 and "driver-2" in r.stderr


def test_session_claim_default_dir_is_git_common_dir_not_a_site_path(tmp_path):
    sh = Path(__file__).resolve().parents[3] / "tools" / "hpc" / "session_claim.sh"
    text = sh.read_text()
    assert "DarioDemo" not in text and "--git-common-dir" in text and "SESSION_CLAIMS_DIR" in text
    for md in ("AGENTS.md", "CLAUDE.md"):
        body = (sh.parents[2] / md).read_text()
        assert "\\n\n## Shared checkouts" not in body and "\n\\n\n" not in body, md  # no literal backslash-n line


def test_driver_is_single_instance_stoppable_and_records_a_manifest():
    drv = (CAMP / "deployments-lux" / "run-hypotheses-driver.sh").read_text()
    assert 'flock -n 9' in drv and "driver.lock" in drv
    assert '"${root}/STOP"' in drv and "driver.heartbeat" in drv and "campaign_agents.env_guard record" in drv
    assert "sendmail" in drv and "SLURM_JOB_PREFIX" in drv
    assert '"${engine}/.venv/bin/python"' in drv


def test_watchdog_restarts_only_when_no_driver_holds_the_lock(tmp_path):
    import fcntl
    import subprocess

    wd = CAMP / "deployments-lux" / "driver-watchdog.sh"
    text = wd.read_text()
    assert "install)" in text and "*/10 * * * *" in text and "flock -n 8" in text
    root = tmp_path / "run"
    (root / "agents").mkdir(parents=True)
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "tmux").write_text('#!/bin/sh\necho "$@" >> "$TMUX_CALLS"\n')
    (fake / "tmux").chmod(0o755)
    env = {"PATH": f"{fake}:/usr/bin:/bin", "DRIVER_ROOT": str(root), "CAMPAIGN_ID": "test", "TMUX_CALLS": str(tmp_path / "calls"),
           "DRIVER_MAIL_TO": ""}
    with open(root / "agents" / "driver.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        subprocess.run(["bash", str(wd)], env=env, capture_output=True, timeout=30)
    assert not (tmp_path / "calls").exists()
    subprocess.run(["bash", str(wd)], env=env, capture_output=True, timeout=30)
    calls = (tmp_path / "calls").read_text()
    # Killed by exact name, so another campaign's walloy-driver-<id> session is never matched.
    assert "kill-session -t =walloy-driver\n" in calls and "new -d -s walloy-driver " in calls
    (root / "STOP").touch()
    (tmp_path / "calls").unlink()
    subprocess.run(["bash", str(wd)], env=env, capture_output=True, timeout=30)
    assert not (tmp_path / "calls").exists()


def test_campaign_checks_are_cycle_shared_and_jobs_carry_the_campaign_prefix():
    campaign = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    shared = set(campaign["execution_policy"]["cycle_shared_stages"])
    assert {"offline_checks", "generate_inputs", "stage_pseudopotentials"} <= shared
    assert shared.isdisjoint({"finetune", "finetune_ensemble", "hpo", "mlip_qualification", "host_properties",
                              "active_learning"})
    for rel in ("stages/active_learning_fanout.sh", "stages/finetune.sh", "stages/finetune_ensemble.sh"):
        assert "${SLURM_JOB_PREFIX:-walloy}" in (CAMP / rel).read_text(), rel
    fan = (CAMP / "stages" / "active_learning_fanout.sh").read_text()
    assert 'CAMPAIGN_ROOT:-/nonexistent}/STOP' in fan


def test_agent_instructions_carry_the_session_rules():
    repo = Path(__file__).resolve().parents[3]
    for md in ("AGENTS.md", "CLAUDE.md"):
        text = (repo / md).read_text()
        assert "session_claim.sh check" in text and "STOP" in text, md


def test_driver_and_watchdog_take_the_run_from_campaign_id_not_a_fixed_path():
    for name in ("run-hypotheses-driver.sh", "driver-watchdog.sh"):
        text = (CAMP / "deployments-lux" / name).read_text()
        assert "CAMPAIGN_ID:?" in text and "walloy-full-campaign-20261208" not in text, name


def test_driver_guards_the_environment_and_the_watchdog_upgrades_it():
    drv = (CAMP / "deployments-lux" / "run-hypotheses-driver.sh").read_text()
    wd = (CAMP / "deployments-lux" / "driver-watchdog.sh").read_text()
    assert "campaign_agents.env_guard record" in drv and "DRIVER_ALLOW_ENV_DRIFT" in drv and '> "${root}/STOP"' in drv
    assert "accept-env" in wd and "env-status" in wd and "campaign_agents.env_guard" in wd


def _escalation_fixture(tmp_path):
    from types import SimpleNamespace
    from ase import Atoms
    from matsim_agents.workflows.active_learning.candidates import Candidate
    module = _phase_study_module("dft_escalation")
    cfg = SimpleNamespace(acquisition=SimpleNamespace(min_uncertainty_eV_per_A=0.5), magnetism=None)
    plan = {"shards": []}
    for index in range(3):
        tiers = []
        for tier in (54, 128):
            relative = f"temperatures/T{index:02d}/agents/A000/tier-{tier}/run"
            tiers.append({"tier_sites": tier, "run_dir": relative})
            candidates = [Candidate(candidate_id=f"c-{number}", atoms=Atoms(
                "W2", positions=[[0, 0, 0], [0.5 + 0.11 * number, 0, 0]],
                cell=[20 + index, 20, 20], pbc=True))
                for number in range(20)]
            assert module.capture(cfg, candidates, [float(number + 1) for number in range(20)],
                                  tmp_path, tier, tmp_path / relative) == []
            claim = tmp_path / f"claims/t{tier}-{index}"
            claim.mkdir(parents=True)
            (claim / "explored").touch()
        plan["shards"].append({"tiers": tiers})
    policy = {"max_labels": 50, "per_tier": {"54": 30, "128": 20}, "exploration_seconds": 7200}
    return module, cfg, plan, policy


def test_escalation_capture_and_branch_quotas(tmp_path):
    module, cfg, plan, policy = _escalation_fixture(tmp_path)
    ledger = module.freeze(tmp_path, plan, policy)
    assert ledger["screened"] == 120
    assert ledger["escalated"] <= 50
    counts = Counter()
    for relative, identifiers in ledger["authorized"].items():
        counts[54 if "tier-54/" in relative else 128] += len(identifiers)
    assert counts[54] <= 30 and counts[128] <= 20
    assert ledger["best_excluded_uncertainty"] is not None
    assert module.freeze(tmp_path, plan, policy) == ledger


def test_escalation_waits_for_exploration_then_closes_by_deadline(tmp_path):
    module, cfg, plan, policy = _escalation_fixture(tmp_path)
    (tmp_path / "claims/t54-0/explored").unlink()
    assert module.freeze(tmp_path, plan, policy) is None
    (tmp_path / "escalation/started").write_text("0")
    assert module.freeze(tmp_path, plan, policy)["escalated"] <= 50


def test_escalation_authorization_rejects_tampered_pending_selection(tmp_path):
    from types import SimpleNamespace
    from matsim_agents.workflows.active_learning.labelling import _load_pending_selection, _save_pending_selection
    module, cfg, plan, policy = _escalation_fixture(tmp_path)
    ledger = module.freeze(tmp_path, plan, policy)
    relative = next(iter(ledger["authorized"]))
    cfg.loop = SimpleNamespace()
    module.authorize(cfg, tmp_path, tmp_path / relative)
    assert cfg.loop.max_dft_calculations == len(ledger["authorized"][relative])
    module.authorize(cfg, tmp_path, tmp_path / relative)
    pending = tmp_path / relative / "iteration_0000/pending-selection.json"
    candidates = _load_pending_selection(pending)
    candidates[0].candidate_id = "not-authorized"
    _save_pending_selection(pending, candidates)
    try:
        module.authorize(cfg, tmp_path, tmp_path / relative)
    except ValueError:
        pass
    else:
        raise AssertionError("tampered selection was authorized")


def test_escalation_pilot_pools_separate_both_tiers(tmp_path):
    module = _phase_study_module("active_learning_fanout")
    campaign = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    pools = module.pilot_pools(campaign, 37.5)
    assert {(tier, role) for tier, _, _, _, role in pools} == {
        (54, "explore"), (54, "dft"), (128, "explore"), (128, "dft")}


def test_escalation_saturates_quotas_and_retains_temperature_coverage(tmp_path):
    module, cfg, plan, policy = _escalation_fixture(tmp_path)
    module.environment_key = lambda candidate: str(candidate.atoms.cell[0, 0]) + candidate.candidate_id
    ledger = module.freeze(tmp_path, plan, policy)
    counts = Counter()
    temperatures = {54: set(), 128: set()}
    for relative, identifiers in ledger["authorized"].items():
        tier = 54 if "tier-54/" in relative else 128
        counts[tier] += len(identifiers)
        temperatures[tier].add(Path(relative).parts[1])
        assert "c-19" in identifiers
    assert counts == {54: 30, 128: 20}
    assert ledger["escalated"] == 50
    assert all(len(values) == 3 for values in temperatures.values())
    assert ledger["expanded_labels"] == 120
    assert ledger["best_excluded_uncertainty"] == 14.0


def test_escalation_completed_worker_does_not_recreate_pending_work(tmp_path):
    from types import SimpleNamespace
    module, cfg, plan, policy = _escalation_fixture(tmp_path)
    ledger = module.freeze(tmp_path, plan, policy)
    relative = next(iter(ledger["authorized"]))
    cfg.loop = SimpleNamespace()
    module.authorize(cfg, tmp_path, tmp_path / relative)
    iteration = tmp_path / relative / "iteration_0000"
    (iteration / "pending-selection.json").unlink()
    (iteration / "state.json").write_text(json.dumps({"iteration": 0, "status": "complete"}))
    module.authorize(cfg, tmp_path, tmp_path / relative)
    assert not (iteration / "pending-selection.json").exists()
    assert json.loads((iteration / "state.json").read_text())["status"] == "complete"


def test_escalation_rejects_invalid_quota_ledger(tmp_path):
    from types import SimpleNamespace
    module, cfg, plan, policy = _escalation_fixture(tmp_path)
    ledger = module.freeze(tmp_path, plan, policy)
    relative = next(iter(ledger["authorized"]))
    ledger["per_tier"] = {"54": 50, "128": 0}
    (tmp_path / "escalation/ledger.json").write_text(json.dumps(ledger))
    cfg.loop = SimpleNamespace()
    try:
        module.authorize(cfg, tmp_path, tmp_path / relative)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid tier quota was authorized")


def test_escalation_empty_pool_closes_without_dft(tmp_path):
    module = _phase_study_module("dft_escalation")
    policy = {"max_labels": 50, "per_tier": {"54": 30, "128": 20}, "exploration_seconds": 7200}
    ledger = module.freeze(tmp_path, {"shards": []}, policy)
    assert ledger["escalated"] == 0 and ledger["authorized"] == {}
    assert ledger["best_excluded_uncertainty"] is None


def test_escalation_deduplicates_same_geometry_across_temperatures(tmp_path):
    module, cfg, plan, policy = _escalation_fixture(tmp_path)
    ledger = module.freeze(tmp_path, plan, policy)
    assert ledger["deduplicated"] < ledger["expanded_labels"]
    assert ledger["screened"] == 120
    assert ledger["escalated"] <= ledger["deduplicated"]


def test_escalation_dispatch_guards_select_only_the_closed_pool_phase(tmp_path):
    text = (CAMP / "stages/active_learning_fanout.sh").read_text()
    guards = text.split('while read -r tier pilots nodes minutes role; do\n', 1)[1].split('      key=', 1)[0]
    script = 'set -euo pipefail\nwhile read -r tier pilots nodes minutes role; do\n' + guards
    script += 'printf "%s %s\\n" "$tier" "$role"\ndone\n'
    pools = '54 3 1 120 explore\n54 3 4 120 dft\n128 3 1 75 explore\n128 3 1 75 dft\n'
    for phase, expected in (("explore", ["54 explore", "128 explore"]),
                            ("dft", ["54 dft", "128 dft"]), ("complete", [])):
        result = subprocess.run(["bash", "-c", script], input=pools, text=True,
                                capture_output=True, env={**os.environ, "gate_phase": phase})
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == expected


def test_escalation_worker_explore_captures_without_dft(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import patch
    from ase import Atoms
    from matsim_agents.workflows.active_learning.candidates import Candidate

    worker = _phase_study_module("phonon_al")
    gate = _phase_study_module("dft_escalation")
    run = tmp_path / "temperatures/T00/agents/A000/tier-54/run"
    cfg = SimpleNamespace(loop=SimpleNamespace(out_dir=str(run)),
                          acquisition=SimpleNamespace(min_uncertainty_eV_per_A=0.5), magnetism=None)
    candidate = Candidate(candidate_id="flagged", atoms=Atoms("W2", positions=[[0, 0, 0], [2, 0, 0]]))
    calls = []
    def execute(config, **kwargs):
        calls.append(kwargs)
        assert kwargs["candidate_selector"]([candidate], [1.0], 1) == []
    with patch.dict(sys.modules, {"dft_escalation": gate}), \
         patch.dict(os.environ, {"AL_FANOUT_DIR": str(tmp_path), "AL_PILOT_ROLE": "explore"}), \
         patch.object(sys, "argv", ["phonon_al.py", "ignored.yaml", "--tier", "54"]), \
         patch.object(worker.ALConfig, "from_yaml", return_value=cfg), \
         patch.object(worker, "run_active_learning", side_effect=execute):
        worker.main()
    assert len(calls) == 1
    assert list((tmp_path / "escalation/pool").glob("*.candidates.json"))
    assert not (tmp_path / "escalation/ledger.json").exists()


def test_escalation_worker_dft_uses_authorized_pending_selection(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import patch
    worker = _phase_study_module("phonon_al")
    gate, cfg, plan, policy = _escalation_fixture(tmp_path)
    ledger = gate.freeze(tmp_path, plan, policy)
    relative = next(iter(ledger["authorized"]))
    cfg.loop = SimpleNamespace(out_dir=str(tmp_path / relative))
    with patch.dict(sys.modules, {"dft_escalation": gate}), \
         patch.dict(os.environ, {"AL_FANOUT_DIR": str(tmp_path), "AL_PILOT_ROLE": "dft"}), \
         patch.object(sys, "argv", ["phonon_al.py", "ignored.yaml", "--tier", "54"]), \
         patch.object(worker.ALConfig, "from_yaml", return_value=cfg), \
         patch.object(worker, "run_active_learning") as execute:
        worker.main()
    execute.assert_called_once_with(cfg)
    assert cfg.loop.max_dft_calculations == len(ledger["authorized"][relative])
    assert cfg.loop.resume is True


def test_escalation_branch_ledgers_are_independent(tmp_path):
    results = []
    for branch in ("H00", "H01"):
        module, cfg, plan, policy = _escalation_fixture(tmp_path / branch)
        module.environment_key = lambda candidate: str(candidate.atoms.cell[0, 0]) + candidate.candidate_id
        results.append(module.freeze(tmp_path / branch, plan, policy))
    assert [result["escalated"] for result in results] == [50, 50]


def test_demo_geometry_cache_concurrent_reuse_and_hash_verification(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    counter = tmp_path / "build-count.txt"
    (scripts / "demo_sector_geometry.py").write_text("DIMENSION = 1\n")
    (scripts / "build_demo_sector.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--out',type=Path); "
        "p.add_argument('--max-mesh-cm'); p.add_argument('--min-mesh-cm'); a=p.parse_args()\n"
        f"with Path({str(counter)!r}).open('a') as f: f.write('build\\n')\n"
        "(a.out/'dagmc.h5m').write_bytes(b'geometry'); (a.out/'geometry.json').write_text('{}')\n")
    command = [sys.executable, str(CAMP / "stages/shared_demo_geometry.py"),
               "--scripts", str(scripts), "--python", sys.executable, "--cache", str(tmp_path / "cache")]
    processes = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for _ in range(4)]
    paths = []
    for process in processes:
        stdout, stderr = process.communicate(timeout=30)
        assert process.returncode == 0, stderr
        paths.append(stdout.strip())
    assert len(set(paths)) == 1
    assert counter.read_text().splitlines() == ["build"]
    manifest = json.loads((Path(paths[0]) / "geometry-cache.json").read_text())
    assert set(manifest["sha256"]) == {"dagmc.h5m", "geometry.json"}
    (Path(paths[0]) / "dagmc.h5m").write_bytes(b'corrupt')
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0 and "hash mismatch" in result.stderr


def test_demo_geometry_cache_invalidates_generator_or_mesh_changes(tmp_path):
    module = _phase_study_module("shared_demo_geometry")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "demo_sector_geometry.py").write_text("DIMENSION = 1\n")
    (scripts / "build_demo_sector.py").write_text(
        "import argparse\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--out',type=Path); "
        "p.add_argument('--max-mesh-cm'); p.add_argument('--min-mesh-cm'); a=p.parse_args()\n"
        "(a.out/'dagmc.h5m').write_bytes(b'geometry'); (a.out/'geometry.json').write_text('{}')\n")
    first = module.shared_geometry(scripts, Path(sys.executable), tmp_path / "cache")
    second = module.shared_geometry(scripts, Path(sys.executable), tmp_path / "cache", maximum=10.0)
    (scripts / "demo_sector_geometry.py").write_text("DIMENSION = 2\n")
    third = module.shared_geometry(scripts, Path(sys.executable), tmp_path / "cache")
    assert len({first, second, third}) == 3
    stage = (CAMP / "stages/demo_sector_transport.sh").read_text()
    assert '--geometry "${GEOMETRY}" --out "${SEEDS_DIR}/seed-${seed}"' in stage
    assert '"${ARMOUR[@]}"' in stage


def load_tests(loader, tests, pattern):
    """unittest discovery: wrap each module-level test_* function (pytest style) as a test case; `tmp_path` is a fresh temp dir."""
    suite = unittest.TestSuite()
    for name, fn in sorted(globals().items(), key=lambda kv: getattr(kv[1], "__code__", None) and kv[1].__code__.co_firstlineno or 0):
        if not (name.startswith("test_") and inspect.isfunction(fn)):
            continue
        if "tmp_path" in inspect.signature(fn).parameters:
            def run(fn=fn):
                with tempfile.TemporaryDirectory() as d:
                    try:
                        fn(Path(d))
                    except BaseException as exc:  # pytest.skip() inside a plain-unittest run is a skip, not an error
                        if type(exc).__name__ == "Skipped":
                            raise unittest.SkipTest(str(exc)) from None
                        raise
        else:
            run = fn
        suite.addTest(unittest.FunctionTestCase(run, description=name))
    return suite


def test_neb_is_submitted_only_after_both_endpoints_are_accepted(tmp_path, monkeypatch):
    from campaign_agents import coordinator
    run = tmp_path / "neb" / "nonmagnetic"
    for role in ("initial", "final"):
        (run / "relax" / role).mkdir(parents=True)
    (run / "submit-neb.cmd").write_text("echo 4242\n")
    monkeypatch.setattr(coordinator.events, "emit", lambda *a, **k: None)
    (run / "relax" / "initial" / "summary.json").write_text('{"accepted": true}')
    assert coordinator._advance_neb(tmp_path) == []
    (run / "relax" / "final" / "summary.json").write_text('{"accepted": false}')
    assert coordinator._advance_neb(tmp_path) == []
    (run / "relax" / "final" / "summary.json").write_text('{"accepted": true}')
    assert coordinator._advance_neb(tmp_path) == ["4242"]
    assert coordinator._advance_neb(tmp_path) == []
