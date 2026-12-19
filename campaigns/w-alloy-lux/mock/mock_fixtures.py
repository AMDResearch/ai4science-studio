#!/usr/bin/env python3
"""Synthetic stand-ins for upstream stage outputs that need QE, OpenMC or a GPU, for the mock campaign test.

    mock_fixtures.py OUTPUT_DIR host|alloy|mlip|cascades ...

Every file is stamped "MOCK": the numbers are made up and exist only so the real downstream stage can read a file of the
right name and shape. Shapes follow the engine records the Studio stages read (see assemble_ft_bundle.py and
classification_inputs.py for the field-by-field sources)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

out = Path(sys.argv[1])
MOCK = {"MOCK": "synthetic fixture for the integration test; not a result"}
ELEMENTS = {  # element: (a0 [A], E [eV/atom], phonon THz scale, unstable GSF [J/m2]); invented, W-like magnitudes
    "W": (3.17, -12.9, 5.0, 1.8),
    "Ta": (3.30, -11.8, 3.8, 1.2),
    "Cr": (2.88, -9.6, 6.0, 1.9),
    "V": (3.03, -9.1, 6.2, 1.1),
    "Hf": (3.50, -9.8, 3.0, 0.9),
    "Mo": (3.15, -10.9, 5.5, 1.6),
}


def write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**MOCK, **doc}, indent=1) + "\n")


def host() -> None:
    for el, (a0, energy, thz, gsf) in ELEMENTS.items():
        d = out / "host" / el
        write(d / "equilibrium.json", {"converged": True, "lattice_parameter_A": a0, "bulk_energy_eV_atom": energy})
        freqs = [thz * f for f in (0.4, 0.7, 1.0, 1.2, 0.9, 0.6)]
        write(d / "phonons.json", {"n_atoms": 54, "n_imaginary": 0, "frequencies_THz": freqs})
        write(d / "stacking_fault_gsf_110_111.json", {"unstable_J_m2": gsf})


def alloy() -> None:
    entries = []
    for t in (300.0, 600.0, 1000.0, 1500.0):
        entries.append(
            {
                "phase_id": "alloy-bcc",
                "formula": "W8Ta2Cr2V2Hf1Mo1",
                "method_signature": "hydragnn-branch7-omat24:harmonic",
                "temperature_K": t,
                "static_energy_eV_per_atom": -11.7,
                "n_atoms": 16,
                "configurational_free_energy_eV_per_atom": -8.617e-5 * t * 1.2,
                "temperature_sampled": True,   # the engine's own MC entries are sampled at their temperature
                "free_energy_method": "ideal_solution",
            }
        )
    write(out / "alloy" / "out" / "alloy.json", {"finite_temperature_entries": entries})


def mlip() -> None:
    """The model configuration a stage copies; not a qualification record (none is written)."""
    import os

    import subprocess
    import sys

    logdir, checkpoint = os.environ["MATSIM_HYDRAGNN_LOGDIR"], os.environ["MATSIM_HYDRAGNN_CHECKPOINT"]
    d = out / "mlip-qualification"
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"mlip": {"backend": "hydragnn", "logdir": logdir, "checkpoint": checkpoint, "device": "cpu",
                    "precision": "fp64", "max_neighbours": 80, "spin": 1.0}}
    path = d / "mlip-eval.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    # The block every production stage gets (newhead, magnetic moments), not a hand-written copy.
    apply = Path(__file__).resolve().parents[1] / "stages" / "apply_mlip_model.py"
    subprocess.run([sys.executable, str(apply), str(path), "mlip"], check=True)


def cascades() -> None:
    root = out / "cascades" / "mock-run"
    write(root / "report.json", {"statistics": {"observable": "surviving_frenkel_pairs", "n_run": 2, "n_usable": 2, "mean": 14.0, "sem": 1.0, "stopping": "mock"}})
    for i, (v, n, vc, ic) in enumerate(((13, 13, 6, 2), (15, 15, 8, 4))):
        write(
            root / "tasks" / f"task-{i:05d}.json",
            {"id": i, "numerically_stable": True, "boundary_ok": True, "n_frenkel_pairs": v, "n_vacancies": v, "n_interstitials": n, "n_vacancies_clustered": vc, "n_interstitials_clustered": ic},
        )


def clusterdyn() -> None:
    """Only the field the classification reads (temperature_K), from the campaign's own cluster-dynamics config."""
    cfg = yaml.safe_load(next(Path(out).parent.glob("campaign/config/cluster-dynamics-lux.yaml")).read_text())
    write(out / "cluster-dynamics" / "out" / "cluster-dynamics.json", {"temperature_K": cfg["temperature_K"]})


FIXTURES = {"host": host, "alloy": alloy, "mlip": mlip, "cascades": cascades, "clusterdyn": clusterdyn}
for name in sys.argv[2:]:
    FIXTURES[name]()
    print(f"fixture {name} written under {out}")
