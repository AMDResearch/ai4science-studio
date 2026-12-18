"""QE vacancy-hop NEB for one branch composition and one magnetic state, from QE-relaxed endpoints.

  python defect_migration_qe.py relax  CONFIG STATE OUT   (pw.x relax of both endpoints, fixed cell)
  python defect_migration_qe.py neb    CONFIG STATE OUT   (neb.x from the relaxed endpoints)

CONFIG is the stage's neb-config.yaml. Both steps run inside a Slurm allocation; QE is launched with
srun over that allocation. A relaxed endpoint is accepted only when pw.x converged and its largest
atomic force is below FORCE_TOL_EV_A; otherwise the NEB step refuses to start.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from ase.io import read, write

FORCE_TOL_EV_A = 0.05


def _pair_and_qe(config: Path, state: str):
    import matsim_agents.cli.neb as neb_cli
    from matsim_agents.backends.dft.qe_neb import QENebMagnetism

    data, pair, qe = neb_cli._load(config)
    selected = neb_cli._surveyed_state(data, pair, state)
    qe = qe.model_copy(update={
        "magnetic_config": QENebMagnetism(
            spin_polarized=selected.spin_polarized, atom_ids=selected.atom_ids, species=selected.species,
            group_labels=selected.group_labels, qe_starting_magnetization=selected.qe_starting_magnetization),
        "nspin": 2 if selected.spin_polarized else 1,
        "starting_magnetization": {},
    })
    return data, pair, qe, selected


def _launcher(nodes: int, ranks_per_node: int) -> list[str]:
    return ["srun", "-N", str(nodes), "-n", str(nodes * ranks_per_node), "-c", "4",
            f"--gpus-per-node={ranks_per_node}", "--gpu-bind=closest"]


def relax(config: Path, state: str, out: Path, role: str) -> None:
    from matsim_agents.backends.dft.qe_checkpoint import QECheckpointConfig
    from matsim_agents.backends.dft.qe_relax import QESettings, run_pw, write_pw_input

    data, pair, qe, selected = _pair_and_qe(config, state)
    nodes = int(os.environ["RELAX_NODES"])
    summary = {"state": state, "role": role, "force_tol_eV_A": FORCE_TOL_EV_A}
    for atoms in ({"initial": pair.initial, "final": pair.final}[role],):
        work = out / "relax" / role
        work.mkdir(parents=True, exist_ok=True)
        settings = QESettings(
            pseudo_dir=qe.pseudo_dir, calculation="relax", ecutwfc_ry=qe.ecutwfc_ry, ecutrho_ry=qe.ecutrho_ry,
            occupations=qe.occupations, smearing="mv", degauss_ry=qe.degauss_ry, kpts=tuple(qe.kpts),
            conv_thr_ry=qe.conv_thr_ry, pseudopotentials=dict(qe.pseudopotentials),
            # QE tests each Cartesian component; |F| < 0.05 eV/A needs components < 0.05/sqrt(3).
            forc_conv_thr_ry_au=FORCE_TOL_EV_A / (np.sqrt(3.0) * 25.71104309541616))
        path = write_pw_input(atoms, settings, str(work / "pw.in"),
                              magnetic_config=selected if selected.spin_polarized else None)
        launcher = [*_launcher(nodes, 8), os.environ["PW_BIN"], "-nk", os.environ.get("RELAX_NPOOL", "4"),
                    "-in", "{input}"]
        result = run_pw(path, str(work), launcher, checkpoint=QECheckpointConfig(enabled=True))
        relaxed = read(work / "pw.out", index=-1, format="espresso-out")
        relaxed.set_array("atom_id", atoms.get_array("atom_id"))
        ok = bool(result.converged and result.job_done and result.final_max_force_eV_per_A is not None
                  and result.final_max_force_eV_per_A < FORCE_TOL_EV_A
                  and np.allclose(relaxed.cell.array, atoms.cell.array, atol=1e-6))
        write(work / "relaxed.extxyz", relaxed, format="extxyz")
        summary.update(result.to_dict(), accepted=ok)
    (work / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    raise SystemExit(0 if ok else 4)


def neb(config: Path, state: str, out: Path) -> None:
    from matsim_agents.science.neb.contracts import NebEndpoint, NebTransition, build_correspondence
    from matsim_agents.science.defects.point_defects import geometry_fingerprint
    from matsim_agents.workflows.neb.workflow import run_neb_workflow

    roles = ("initial", "final")
    summaries = {r: out / "relax" / r / "summary.json" for r in roles}
    if not all(p.is_file() and json.loads(p.read_text())["accepted"] for p in summaries.values()):
        raise SystemExit(f"BLOCKED: {state} endpoints did not relax below {FORCE_TOL_EV_A} eV/A")
    data, pair, qe, _ = _pair_and_qe(config, state)
    relaxed = {role: read(out / "relax" / role / "relaxed.extxyz") for role in ("initial", "final")}

    def endpoint(old: NebEndpoint, atoms) -> NebEndpoint:
        record = old.model_dump(mode="python")
        record.update(geometry_fingerprint=geometry_fingerprint(atoms), status="relaxed",
                      relaxation_converged=True, method=f"qe-relax-{qe.config_hash()[:12]}",
                      provenance={"relaxation": ";".join(str(p) for p in summaries.values())})
        return NebEndpoint.model_validate(record)

    initial = endpoint(pair.transition.initial, relaxed["initial"])
    final = endpoint(pair.transition.final, relaxed["final"])
    transition = NebTransition.model_validate({
        **pair.transition.model_dump(mode="python"), "initial": initial, "final": final,
        "correspondence": build_correspondence(initial, final)})
    pair = replace(pair, initial=relaxed["initial"], final=relaxed["final"], transition=transition)
    nodes = int(os.environ["NEB_NODES"])
    # Image groups: at most one per node and per interior image; neb.x needs a divisor of the rank count.
    cap = max(1, min(nodes, int(qe.n_images) - 2))
    nimage = max(n for n in range(1, cap + 1) if (nodes * 8) % n == 0)
    # Same 4 k-point pools as the endpoint relaxations; plane-wave groups spanning nodes killed every r4 NEB.
    npool = max(p for p in (1, 2, 4) if (nodes * 8 // nimage) % p == 0)
    qe = qe.model_copy(update={"neb_executable": os.environ["NEB_BIN"],
                               "launcher": tuple(_launcher(nodes, 8)),
                               "nimage": nimage, "npool": npool})
    outcome = run_neb_workflow(pair, qe, out / "neb", dispatch=True, method_id=data.get("method_id"))
    if outcome.result is None:
        raise SystemExit("; ".join(outcome.plan.reasons) or "NEB produced no result")
    print(f"{state}: {outcome.result.state}")


if __name__ == "__main__":
    mode, config, state, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    {"relax": relax, "neb": neb}[mode](config, state, out, *sys.argv[5:])
