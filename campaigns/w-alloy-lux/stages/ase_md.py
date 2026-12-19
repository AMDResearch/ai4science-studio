#!/usr/bin/env python3
"""Reproducible NVT/NVE sampling using the campaign's existing MLIP calculator."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate(settings):
    if settings["ensemble"] not in ("NVT", "NVE"):
        raise ValueError("only Langevin NVT and velocity-Verlet NVE are supported")
    for key in ("temperature_K", "timestep_fs", "friction_per_fs"):
        if not np.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("equilibration_steps", "production_steps", "sample_interval", "checkpoint_interval", "seed"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < (0 if key in ("seed", "equilibration_steps") else 1):
            raise ValueError(f"invalid integer setting {key}")
    if settings["production_steps"] < 2 * settings["sample_interval"]:
        raise ValueError("production needs at least two recorded samples")


def run(atoms, calculator, settings, model_identity, out, *, resume=False, maximum_steps=None):
    from ase import units
    from ase.constraints import FixCom
    from ase.io import read, write
    from ase.io.trajectory import Trajectory
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.md.verlet import VelocityVerlet

    validate(settings)
    if maximum_steps is not None and (isinstance(maximum_steps, bool) or not isinstance(maximum_steps, int) or maximum_steps < 1):
        raise ValueError("maximum_steps must be a positive integer")
    if atoms.constraints or len(atoms) < 2:
        raise ValueError("runner requires at least two unconstrained atoms; center of mass is constrained internally")
    if not np.isfinite(atoms.positions).all():
        raise ValueError("initial positions must be finite")
    if settings.get("record_stress") and (not atoms.pbc.all() or atoms.cell.rank != 3):
        raise ValueError("pressure logging requires a fully periodic 3D cell")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    identity = {"settings": settings, "model": model_identity,
        "structure": {"numbers": atoms.numbers.tolist(), "positions": atoms.positions.tolist(),
                      "cell": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist(),
                      "momenta": atoms.get_momenta().tolist() if atoms.has("momenta") else None,
                      "magmoms": atoms.get_initial_magnetic_moments().tolist()},
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    signature = fingerprint(identity)
    state_path = out / "restart.json"
    lock = (out / ".md.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        rng = np.random.default_rng(settings["seed"])
        completed, rows = 0, []
        if resume:
            state = json.loads(state_path.read_text())
            if state["signature"] != signature:
                raise ValueError("restart settings, structure, implementation or model identity changed")
            restart = out / state["structure_file"]
            if hashlib.sha256(restart.read_bytes()).hexdigest() != state["structure_sha256"]:
                raise ValueError("restart structure hash mismatch")
            atoms = read(restart)
            completed, rows = state["completed_steps"], state["samples"]
            rng.bit_generator.state = state["rng_state"]
        elif state_path.exists() or any(out.glob("segment-*.traj")):
            raise ValueError("existing MD output requires --resume or a new output directory")
        atoms.calc = calculator
        atoms.set_constraint(FixCom())
        if not resume:
            MaxwellBoltzmannDistribution(atoms, temperature_K=settings["temperature_K"], rng=rng)
            Stationary(atoms)
        if settings["ensemble"] == "NVT":
            dynamics = Langevin(atoms, settings["timestep_fs"] * units.fs,
                temperature_K=settings["temperature_K"], friction=settings["friction_per_fs"] / units.fs,
                rng=rng, fixcm=False)
        else:
            dynamics = VelocityVerlet(atoms, settings["timestep_fs"] * units.fs)
        total = settings["equilibration_steps"] + settings["production_steps"]
        stop = total if maximum_steps is None else min(total, completed + maximum_steps)
        started = time.monotonic()
        segment = out / f"segment-{completed:012d}-{time.time_ns()}.traj"
        with Trajectory(segment, "w", atoms) as trajectory:
            for step in range(completed + 1, stop + 1):
                dynamics.run(1)
                if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.get_forces()).all():
                    raise ValueError("MD produced nonfinite geometry or forces")
                if step % settings["sample_interval"] == 0:
                    potential, kinetic = float(atoms.get_potential_energy()), float(atoms.get_kinetic_energy())
                    production = step > settings["equilibration_steps"]
                    row = {"step": step, "time_fs": step * settings["timestep_fs"],
                           "phase": "production" if production else "equilibration",
                           "energy_eV": potential + kinetic, "potential_energy_eV": potential,
                           "kinetic_energy_eV": kinetic, "temperature_K": float(atoms.get_temperature()),
                           "volume_A3": float(atoms.get_volume()) if atoms.cell.rank == 3 else None,
                           "pressure_GPa": None, "elapsed_segment_seconds": time.monotonic() - started}
                    if settings.get("record_stress"):
                        if not atoms.pbc.all() or atoms.cell.rank != 3:
                            raise ValueError("pressure logging requires a fully periodic 3D cell")
                        stress = atoms.get_stress(voigt=False, include_ideal_gas=True) / units.GPa
                        if not np.isfinite(stress).all():
                            raise ValueError("MD produced nonfinite stress")
                        row["stress_GPa"] = stress.tolist()
                        row["pressure_GPa"] = -float(np.trace(stress)) / 3
                    if not np.isfinite([potential, kinetic, row["temperature_K"]]).all():
                        raise ValueError("nonfinite MD observables")
                    rows.append(row)
                    atoms.info.update(md_step=step, md_phase=row["phase"])
                    trajectory.write(atoms)
                if step % settings["checkpoint_interval"] == 0 or step == stop:
                    restart = out / f"restart-{step:012d}.traj"
                    write(restart, atoms)
                    state = {"signature": signature, "identity": identity, "completed_steps": step,
                        "structure_file": restart.name, "structure_sha256": hashlib.sha256(restart.read_bytes()).hexdigest(),
                        "rng_state": rng.bit_generator.state, "samples": rows,
                        "status": "complete" if step == total else "interrupted"}
                    temporary = out / "restart.json.tmp"
                    temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
                    temporary.replace(state_path)
        production = [row for row in rows if row["phase"] == "production"]
        summary = {"signature": signature, "ensemble": settings["ensemble"], "completed_steps": stop,
                   "complete": stop == total, "production_samples": len(production),
                   "model": model_identity, "settings": settings,
                   "scope": "trajectory diagnostics; timestep, sampling and finite-size convergence not established"}
        if production:
            energy = np.array([row["energy_eV"] for row in production])
            summary["energy_range_eV_atom"] = float(np.ptp(energy) / len(atoms))
            summary["mean_temperature_K"] = float(np.mean([row["temperature_K"] for row in production]))
            if settings["ensemble"] == "NVE" and len(production) >= 2:
                times = np.array([row["time_fs"] for row in production])
                summary["energy_drift_eV_atom_ps"] = float(np.polyfit(times, energy / len(atoms), 1)[0] * 1000)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        return summary
    finally:
        lock.close()


def main():
    from ase.io import read
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.backends.mlip.gate import model_hash
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--mlip-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    settings = json.loads(args.plan.read_text())
    atoms = read((args.plan.parent / settings.pop("structure")).resolve())
    config = load_mlip_config(args.mlip_config)
    result = run(atoms, make_mlip_calculator(config), settings, model_hash(config), args.out, resume=args.resume)
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())