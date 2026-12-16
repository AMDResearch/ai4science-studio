#!/usr/bin/env python3
"""Prepare and collect isolated constrained noncollinear QE calibration data; never submit or merge training labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

RY_EV = 13.605693122994
NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def render(atoms, vectors, protocol, pseudo_dir):
    from ase.io.espresso import write_espresso_in
    from io import StringIO
    vectors = np.asarray(vectors, dtype=float)
    if vectors.shape != (len(atoms), 3) or not np.isfinite(vectors).all():
        raise ValueError("one finite target constraint vector is required per atom")
    if np.linalg.norm(vectors, axis=1).max() >= 1:
        raise ValueError("pilot targets must have magnitude below one to avoid QE's alternate initialization-unit interpretation")
    if not any(np.linalg.norm(vector) > 0 for vector in vectors):
        raise ValueError("atomic constraints require at least one nonzero target")
    species, labels = [], []
    for symbol, vector in zip(atoms.get_chemical_symbols(), vectors):
        key = (symbol, tuple(vector))
        if key not in species:
            species.append(key)
        labels.append(f"{symbol}{species.index(key)+1}")
    system = {"ecutwfc": protocol["ecutwfc_ry"], "ecutrho": protocol["ecutrho_ry"],
              "input_dft": protocol["functional"], "occupations": "smearing", "smearing": "mv",
              "degauss": protocol["degauss_ry"], "noncolin": True, "lspinorb": False,
              "nosym": True, "noinv": True, "constrained_magnetization": "atomic",
              "lambda": protocol["lambda_ry"]}
    for index, (_, vector) in enumerate(species, start=1):
        magnitude = float(np.linalg.norm(vector))
        system[f"starting_magnetization({index})"] = magnitude
        system[f"angle1({index})"] = math.degrees(math.acos(np.clip(vector[2]/magnitude, -1, 1))) if magnitude else 0
        system[f"angle2({index})"] = math.degrees(math.atan2(vector[1], vector[0])) if magnitude else 0
    data = {"control": {"calculation": "scf", "prefix": "magcal", "outdir": "./tmp",
                         "pseudo_dir": str(pseudo_dir), "verbosity": "high", "tprnfor": True, "tstress": True},
            "system": system, "electrons": {"conv_thr": protocol["conv_thr"], "mixing_beta": 0.1,
                                               "mixing_ndim": 12, "electron_maxstep": 300}}
    stream = StringIO()
    write_espresso_in(stream, atoms, input_data=data, pseudopotentials=protocol["pseudopotentials"],
                      kpts=tuple(protocol["kpts"]), koffset=(0, 0, 0))
    text = stream.getvalue()
    text = re.sub(r"(?im)^(\s*ntyp\s*=).*", lambda match: f"{match[1]} {len(species)}", text)
    species_cards = []
    for index, (symbol, _) in enumerate(species, start=1):
        mass = atoms[atoms.get_chemical_symbols().index(symbol)].mass
        species_cards.append(f"{symbol}{index} {mass:.10f} {protocol['pseudopotentials'][symbol]}")
    text = re.sub(r"(?ms)^ATOMIC_SPECIES\s*\n.*?(?=^\s*(?:K_POINTS|CELL_PARAMETERS|ATOMIC_POSITIONS))",
                  "ATOMIC_SPECIES\n" + "\n".join(species_cards) + "\n\n", text)
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("ATOMIC_POSITIONS"):
            for atom_index in range(len(atoms)):
                parts = lines[index+atom_index+1].split()
                parts[0] = labels[atom_index]
                lines[index+atom_index+1] = " ".join(parts)
            break
    return "\n".join(lines) + "\n"


def prepare(plan, root, out, pseudo_dir):
    from ase.io import read, write
    from matsim_agents.backends.dft.pseudo_validation import require_valid_pseudopotentials
    protocol = plan["protocol"]
    if protocol["ecutwfc_ry"] != 180 or protocol["ecutrho_ry"] != 2160 or protocol["functional"] != "PBE":
        raise ValueError("calibration pilot must retain campaign PBE 180/2160 Ry protocol")
    if any(not math.isfinite(protocol[key]) or protocol[key] <= 0 for key in ("lambda_ry", "conv_thr", "degauss_ry")):
        raise ValueError("constraint strength and SCF threshold must be positive")
    if (len(protocol["kpts"]) != 3 or any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in protocol["kpts"])):
        raise ValueError("explicit positive k-point triples are required")
    if not plan["structures"] or not plan["linear_strains"] or not plan["displacements_A"]:
        raise ValueError("pilot must contain structures, strains and displacements")
    if any(not math.isfinite(value) or abs(value) > 0.03 for value in plan["linear_strains"]):
        raise ValueError("pilot linear strains must be finite and within three percent")
    if any(not math.isfinite(value) or abs(value) > 0.1 for value in plan["displacements_A"]):
        raise ValueError("pilot displacements must be finite and within 0.1 A")
    require_valid_pseudopotentials(protocol["pseudopotentials"], pseudo_dir,
        ecutwfc_ry=180, ecutrho_ry=2160, functional="PBE")
    pseudo_hashes = {symbol: hashlib.sha256((pseudo_dir / name).read_bytes()).hexdigest()
                     for symbol, name in protocol["pseudopotentials"].items()}
    signature = identity({"protocol": protocol, "pseudopotentials": pseudo_hashes,
                          "family": "isolated-constrained-noncollinear-calibration-v1"})
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for geometry in plan["structures"]:
        original = read(root / geometry["path"])
        if not original.pbc.all() or not 0 <= geometry["probe_atom"] < len(original):
            raise ValueError("pilot requires periodic structures and a valid probe atom")
        for strain in plan["linear_strains"]:
            for displacement in plan["displacements_A"]:
                atoms = original.copy()
                atoms.set_cell(atoms.cell.array * (1+strain), scale_atoms=True)
                atoms.positions[geometry["probe_atom"], 0] += displacement
                for state in geometry["states"]:
                    split = geometry["split"]
                    if split not in ("calibration", "validation"):
                        raise ValueError("structures require calibration or validation split")
                    text = render(atoms, state["constraint_vectors"], protocol, pseudo_dir)
                    frame_id = "magcal-" + identity({"structure": geometry, "strain": strain,
                        "displacement": displacement, "state": state, "protocol": signature})[:20]
                    directory = out / "cases" / frame_id
                    if directory.exists():
                        raise ValueError(f"refusing to overwrite existing calibration case {directory}")
                    directory.mkdir(parents=True)
                    (directory / "pw.in").write_text(text)
                    write(directory / "structure.extxyz", atoms)
                    record = {"frame_id": frame_id, "split": split, "protocol_sha256": signature,
                        "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "requested_constraint_vectors": state["constraint_vectors"],
                        "constraint_units": "QE mcons atomic constraint coordinates; not interpreted as local muB",
                        "state": state["name"], "geometry": geometry["name"],
                        "strain": strain, "displacement_A": displacement, "n_atoms": len(atoms),
                        "ordinary_training_eligible": False, "path": str(directory.relative_to(out))}
                    (directory / "case.json").write_text(json.dumps(record, indent=2)+"\n")
                    records.append(record)
    (out / "manifest.json").write_text(json.dumps({"schema": "studio.magnetic_calibration.v1",
        "protocol": protocol, "protocol_sha256": signature, "pseudo_sha256": pseudo_hashes,
        "cases": records, "status": "prepared_only_not_submitted",
        "collection_policy": plan["collection_policy"]}, indent=2)+"\n")
    (out / "frames.txt").write_text("\n".join(record["frame_id"] for record in records)+"\n")
    return records


def pilot(out, lambda_ry):
    from ase.build import bulk
    from ase.io import write
    if out.exists():
        raise ValueError("pilot output directory already exists; refusing to overwrite it")
    out.mkdir(parents=True)
    structures = []
    for name, split, sites in (("Cr-bcc", "calibration", None),
                               ("W-Cr-pair-1", "calibration", (26, 27)),
                               ("W-Cr-pair-2", "validation", (0, 27))):
        atoms = bulk("Cr" if sites is None else "W", "bcc", a=2.846 if sites is None else 3.184, cubic=True).repeat((3, 3, 3))
        if sites is not None:
            for index in sites:
                atoms[index].symbol = "Cr"
        path = out / f"{name}.extxyz"
        write(path, atoms)
        magnetic = [index for index, atom in enumerate(atoms) if atom.symbol == "Cr"]
        states = []
        for magnitude in (0.05, 0.10):
            for angle in (0, 90, 180):
                vectors = np.zeros((len(atoms), 3))
                for offset, index in enumerate(magnetic):
                    vectors[index, 2] = magnitude * (1 if offset % 2 == 0 else -1)
                radians = math.radians(angle)
                vectors[magnetic[-1]] = [magnitude * math.sin(radians), 0, magnitude * math.cos(radians)]
                states.append({"name": f"mcons-{magnitude}-angle-{angle}", "constraint_vectors": vectors.tolist()})
        structures.append({"name": name, "path": path.name, "split": split,
                           "probe_atom": magnetic[-1], "states": states})
    plan = {"schema": "studio.magnetic_calibration_plan.v1", "structures": structures,
        "linear_strains": [-0.005, 0, 0.005], "displacements_A": [0, 0.02],
        "protocol": {"functional": "PBE", "ecutwfc_ry": 180, "ecutrho_ry": 2160,
            "kpts": [6, 6, 6], "degauss_ry": 0.01, "conv_thr": 1e-9, "lambda_ry": lambda_ry,
            "pseudopotentials": {"W": "W.pbe-spn-kjpaw_psl.1.0.0.UPF", "Cr": "Cr.pbe-spn-kjpaw_psl.1.0.0.UPF"}},
        "collection_policy": {"local_moment_definition_verified": False, "energy_convention_verified": False,
            "achieved_constraint_quantity": "integrated_moment_muB", "total_energy_contains_penalty": False,
            "constraint_tolerance": 0.02, "maximum_penalty_eV_atom": 0.001},
        "scope": "prepare-only constrained noncollinear pilot; mcons coordinates are not assumed muB; all W local targets are zero; no spin-orbit coupling; no automatic training merge",
        "required_verifications": ["pw.x build supports this atomic-constraint implementation",
            "printed local moment and penalty conventions verified on the actual binary",
            "lambda convergence and constraint residuals", "noncollinear k-point and cutoff convergence",
            "held-out geometry validation remains separate", "constrained forces/stresses not ordinary unconstrained labels"]}
    (out / "pilot-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def parse_output(text, n_atoms):
    if text.count("Program PWSCF") > 1:
        raise ValueError("multiple appended QE sessions require separate output files")
    if "Error in routine" in text or "%%%%" in text:
        raise ValueError("QE reported a fatal error")
    energies = re.findall(r"!\s+total energy\s*=\s*("+NUMBER+r")\s+Ry", text)
    penalties = re.findall(r"constraint energy \(Ry\)\s*=\s*("+NUMBER+r")", text)
    moments = {}
    blocks = re.split(r"atom number\s+(\d+)\s+relative position", text)
    for index in range(1, len(blocks)-1, 2):
        atom_index = int(blocks[index]) - 1
        if atom_index == 0:
            moments = {}
        if not 0 <= atom_index < n_atoms or atom_index in moments:
            raise ValueError("duplicate or invalid atom index in final magnetic report")
        body = blocks[index+1]
        moment = re.search(r"magnetization\s*:\s*("+NUMBER+r")\s+("+NUMBER+r")\s+("+NUMBER+r")", body)
        target = re.search(r"constrained moment\s*:\s*("+NUMBER+r")\s+("+NUMBER+r")\s+("+NUMBER+r")", body)
        normalized = re.search(r"magnetization/charge\s*:\s*("+NUMBER+r")\s+("+NUMBER+r")\s+("+NUMBER+r")", body)
        if moment and target:
            number = lambda value: float(value.replace("D", "E").replace("d", "e"))
            moments[atom_index] = {"integrated_moment_muB": [number(v) for v in moment.groups()],
                "printed_constraint": [number(v) for v in target.groups()],
                "magnetization_per_charge": [number(v) for v in normalized.groups()] if normalized else None}
    if not energies or not penalties or set(moments) != set(range(n_atoms)):
        raise ValueError("missing total energy, penalty or complete atom-resolved vector moments")
    result = {"scf_converged": "convergence has been achieved" in text and "convergence NOT achieved" not in text,
            "job_done": "JOB DONE." in text,
            "raw_total_energy_eV": float(energies[-1].replace("D", "E").replace("d", "e")) * RY_EV,
            "constraint_penalty_eV": float(penalties[-1].replace("D", "E").replace("d", "e")) * RY_EV,
            "moments": [moments[index] for index in range(n_atoms)]}
    if (not math.isfinite(result["raw_total_energy_eV"])
            or not math.isfinite(result["constraint_penalty_eV"]) or result["constraint_penalty_eV"] < 0):
        raise ValueError("nonfinite energy or negative constraint penalty")
    return result


def collect(root):
    manifest = json.loads((root / "manifest.json").read_text())
    policy = manifest["collection_policy"]
    rows = []
    for case in manifest["cases"]:
        directory = root / case["path"]
        output = directory / "pw.out"
        row = {**case, "calibration_ready": False}
        try:
            if hashlib.sha256((directory / "pw.in").read_bytes()).hexdigest() != case["input_sha256"]:
                raise ValueError("input changed after protocol fingerprinting")
            output_bytes = output.read_bytes()
            parsed = parse_output(output_bytes.decode(errors="replace"), case["n_atoms"])
            row.update(parsed)
            row["output_sha256"] = hashlib.sha256(output_bytes).hexdigest()
            if not parsed["scf_converged"] or not parsed["job_done"]:
                raise ValueError("SCF did not finish successfully")
            requested = np.asarray(case["requested_constraint_vectors"])
            printed = np.asarray([moment["printed_constraint"] for moment in parsed["moments"]])
            if not np.allclose(requested, printed, atol=1e-5, rtol=0):
                raise ValueError("QE printed constraint target differs from requested vector")
            if not policy.get("local_moment_definition_verified") or not policy.get("energy_convention_verified"):
                raise ValueError("build-specific moment and penalty-energy conventions require verification")
            convention = policy["achieved_constraint_quantity"]
            if convention not in ("integrated_moment_muB", "magnetization_per_charge"):
                raise ValueError("unknown achieved constraint convention")
            achieved = np.asarray([moment[convention] for moment in parsed["moments"]], dtype=float)
            if achieved.shape != requested.shape:
                raise ValueError("achieved local constraint values are incomplete")
            for key in ("constraint_tolerance", "maximum_penalty_eV_atom"):
                if not math.isfinite(policy[key]) or policy[key] <= 0:
                    raise ValueError("collection tolerances must be finite and positive")
            residual = float(np.max(np.linalg.norm(achieved-requested, axis=1)))
            row["maximum_constraint_residual"] = residual
            if not np.isfinite(residual) or residual > policy["constraint_tolerance"]:
                raise ValueError("achieved magnetic constraint is outside tolerance")
            if parsed["constraint_penalty_eV"] / case["n_atoms"] > policy["maximum_penalty_eV_atom"]:
                raise ValueError("constraint penalty is too large for calibration")
            if policy["total_energy_contains_penalty"] is not True:
                raise ValueError("collector requires verified penalty-inclusive QE total-energy convention")
            row["penalty_subtracted_energy_eV"] = parsed["raw_total_energy_eV"] - parsed["constraint_penalty_eV"]
            row["calibration_ready"] = True
        except (ValueError, OSError, KeyError) as error:
            row["rejection_reason"] = str(error)
        rows.append(row)
    (root / "calibration-results.json").write_text(json.dumps({"cases": rows,
        "ordinary_training_eligible": False, "energy_scope": "constrained diagnostic labels, not automatically merged with collinear training"}, indent=2)+"\n")
    return 0 if rows and all(row["calibration_ready"] for row in rows) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("pilot")
    create.add_argument("--out", type=Path, required=True)
    create.add_argument("--lambda-ry", type=float, required=True)
    build = sub.add_parser("prepare")
    build.add_argument("--plan", type=Path, required=True)
    build.add_argument("--pseudo-dir", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    gather = sub.add_parser("collect")
    gather.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "pilot":
        if not math.isfinite(args.lambda_ry) or args.lambda_ry <= 0:
            parser.error("constraint strength must be finite and positive; converge it before calibration use")
        plan = pilot(args.out, args.lambda_ry)
        print(f"prepared {len(plan['structures'])} pilot geometries and pilot-plan.json; no QE runs submitted")
        return 0
    if args.action == "collect":
        return collect(args.directory)
    plan = json.loads(args.plan.read_text())
    records = prepare(plan, args.plan.parent, args.out, args.pseudo_dir.resolve())
    print(f"prepared {len(records)} isolated constrained magnetic cases; nothing submitted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())