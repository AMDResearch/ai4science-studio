#!/usr/bin/env python3
"""Studio-side adapter: the engine's real cascade, cluster-dynamics and elastic results -> the three
input files of the engine's materials_classification_runner.py. It transcribes records and adds no physics.

    classification_inputs.py OUTPUT_DIR DEST_DIR [--host W]

Writes DEST_DIR/{cascades,cluster_dynamics,finite_temperature}.json and DEST_DIR/provenance.json.
A quantity no engine stage computed is written as null (the runner and classifier then report the
mechanism that needs it as "not assessable"); nothing is estimated, defaulted or borrowed from another state.

Sources (engine records at the pin):
  cascades        <OUTPUT_DIR>/cascades/**/report.json  statistics.mean = mean surviving Frenkel pairs
                  (runner integrated.py), and its sibling tasks/task-*.json for the usable cascades:
                  n_vacancies, n_interstitials, n_{vacancies,interstitials}_clustered
                  (cascade_study.run_task; the clustered counts exist only in records written by an
                  engine with those fields, older records give a null cluster_fraction).
  cluster_dynamics <OUTPUT_DIR>/cluster-dynamics/out/cluster-dynamics.json: temperature_K only. The campaign's
                  cluster model holds the unit defects v and i, so it produces no bubble, swelling or
                  hardening quantity.
  finite_temperature
                  c44_GPa of <OUTPUT_DIR>/alloy-elastic/alloy-elastic.json (scripts/diagnostics/alloy_elastic.py)
                  when every seed is converged and mechanically stable; it is a 0 K value.
                  unstable_gsf_j_m2 of the HOST element only (host/<host>/stacking_fault_gsf_110_111.json
                  unstable_J_m2): bcc has no stable stacking fault and the alloy's was not computed.
                  phase_stability: the verdict of <OUTPUT_DIR>/competing-phases/out/competing-phases-report.json
                  (competing_phases stage) for the target labelled "base"; null when there is no report, no
                  verdict, or a stable/metastable verdict made with non-converged competitors.
                  thermal_expansion_percent is null: the QHA expansion is of the pure elements only.
Exit 3: a required input (the cascade report or the cluster-dynamics result) is missing.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

MISSING = 3


def _find_cascade_report(root: Path) -> Path | None:
    found = sorted((root / "cascades").rglob("report.json"))
    if len(found) > 1:
        raise SystemExit(f"FAIL: several cascade reports: {[str(p) for p in found]}")
    return found[0] if found else None


def cascade_input(report_path: Path) -> dict:
    report = json.loads(report_path.read_text())
    stats = report["statistics"]
    mean = stats.get("mean")
    if mean is None:
        raise SystemExit(f"FAIL: {report_path}: statistics.mean is null (no usable cascades)")
    out: dict = {"mean_frenkel_pairs": mean}
    tasks = sorted((report_path.parent / "tasks").glob("task-*.json"))
    usable = []
    for path in tasks:
        record = json.loads(path.read_text())
        if record.get("numerically_stable") and record.get("boundary_ok"):
            usable.append(record)
    if usable:
        out["mean_vacancies"] = sum(r["n_vacancies"] for r in usable) / len(usable)
        out["mean_interstitials"] = sum(r["n_interstitials"] for r in usable) / len(usable)
        if all("n_vacancies_clustered" in r for r in usable):
            defects = sum(r["n_vacancies"] + r["n_interstitials"] for r in usable)
            clustered = sum(
                r["n_vacancies_clustered"] + r["n_interstitials_clustered"] for r in usable
            )
            if defects > 0:
                out["cluster_fraction"] = clustered / defects
    return {"statistics": out, "n_usable_task_records": len(usable)}


def _phase_stability(root: Path, label: str = "base") -> tuple[str | None, str]:
    """Verdict of the engine competing-phases report for the as-built alloy target, else (None, why not).

    A verdict reached with competing phases dropped for non-convergence can only prove "unstable" (a missing
    competitor can hide a lower hull, never create one), so an incomplete "stable"/"metastable" stays not assessed.
    """
    report = root / "competing-phases" / "out" / "competing-phases-report.json"
    if not report.is_file():
        return None, "not assessed: no competing-phases report (run the competing_phases stage with RUN=1)"
    data = json.loads(report.read_text())
    row = next((t for t in data.get("targets", []) if t.get("label") == label), None)
    if row is None or row.get("phase_stability") is None:
        return None, f"not assessed: competing-phases report has no verdict for target {label!r}"
    verdict = row["phase_stability"]
    if verdict != "unstable" and not row.get("verdict_complete", False):
        return None, (
            f"not assessed: {verdict} verdict is incomplete, competing phases did not converge: "
            f"{row.get('dropped_competing_phases')}"
        )
    return verdict, (
        f"competing-phases-report.json target {label!r}: {verdict}, "
        f"{row.get('energy_above_hull_eV_per_atom')} eV/atom above the hull at {row.get('operating_temperature_K')} K; "
        "MLIP only, fixed prototype set, 0 K energies plus ideal configurational entropy, DFT validation pending (final step)"
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("dest_dir", type=Path)
    parser.add_argument("--host", default="W", help="host element of the host_properties results")
    parsed = parser.parse_args(argv)
    root, dest, host = parsed.output_dir, parsed.dest_dir, parsed.host
    dest.mkdir(parents=True, exist_ok=True)

    report = _find_cascade_report(root)
    cd = root / "cluster-dynamics" / "out" / "cluster-dynamics.json"
    missing = []
    if report is None:
        missing.append(f"{root}/cascades/**/report.json")
    if not cd.is_file():
        missing.append(str(cd))
    if missing:
        print(f"BLOCKED (exit {MISSING}): missing {missing}")
        return MISSING

    cascades = cascade_input(report)
    temperature = json.loads(cd.read_text())["temperature_K"]
    (dest / "cascades.json").write_text(json.dumps({"statistics": cascades["statistics"]}, indent=2))
    (dest / "cluster_dynamics.json").write_text(json.dumps({"temperature_K": temperature}, indent=2))

    notes = {
        "phase_stability": "not assessed: no competing-phases report (run the competing_phases stage with RUN=1)",
        "thermal_expansion_percent": "not computed for the alloy (QHA is of the pure elements)",
    }
    ft: dict = {"temperature_K": temperature, "phase_stability": None, "thermal_expansion_percent": None}
    ft["phase_stability"], notes["phase_stability"] = _phase_stability(root)
    elastic = root / "alloy-elastic" / "alloy-elastic.json"
    if elastic.is_file():
        e = json.loads(elastic.read_text())
        if e.get("converged") and e.get("mechanically_stable"):
            ft["elastic_c44_gpa"] = e["c44_GPa"]
            notes["elastic_c44_gpa"] = (
                f"alloy-elastic.json: mean over seeds {e['seeds']} at 0 K, std {e.get('c44_std_GPa')}"
            )
        else:
            notes["elastic_c44_gpa"] = "alloy-elastic.json is not converged or not mechanically stable"
    else:
        notes["elastic_c44_gpa"] = "no alloy-elastic.json (run the alloy_elastic stage)"
    gsf = root / "host" / host / "stacking_fault_gsf_110_111.json"
    if gsf.is_file() and "unstable_J_m2" in (g := json.loads(gsf.read_text())):
        ft["unstable_gsf_j_m2"] = g["unstable_J_m2"]
        notes["unstable_gsf_j_m2"] = f"pure host {host} {{110}}<111>, not the alloy"
    else:
        notes["unstable_gsf_j_m2"] = f"no host {host} stacking_fault_gsf_110_111.json"
    notes["temperature_K"] = (
        "taken from the cluster-dynamics result; no finite-temperature quantity enters, c44 is 0 K"
    )
    damage_path = root / "radiation" / "demo-sector" / "armour-damage.json"
    damage = None
    if damage_path.is_file():
        damage = json.loads(damage_path.read_text())
        if not all(math.isfinite(damage[key]) and damage[key] >= 0 for key in
                   ("armour_nrt_dpa_per_s", "armour_nrt_dpa_per_fpy")):
            raise ValueError(f"{damage_path}: invalid NRT dpa rate")
        notes["armour_nrt_dpa_per_fpy"] = (
            f"{damage_path}: OpenMC armour damage-energy NRT estimate, "
            "not an arc-dpa or surviving-defect rate; not included in classifier risk scores"
        )
    (dest / "finite_temperature.json").write_text(json.dumps(ft, indent=2))
    (dest / "provenance.json").write_text(
        json.dumps(
            {
                "cascade_report": str(report),
                "n_usable_task_records": cascades["n_usable_task_records"],
                "cluster_dynamics": str(cd),
                "armour_damage": damage,
                "notes": notes,
            },
            indent=2,
        )
    )
    print(f"classification inputs -> {dest}")
    for key, note in notes.items():
        print(f"  {key}: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
