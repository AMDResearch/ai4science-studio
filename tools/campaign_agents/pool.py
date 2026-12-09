"""Frozen equal-access DFT label pools assembled at cycle boundaries."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def _file(path: Path) -> dict:
    data = path.read_bytes()
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(data).hexdigest(),
            "frames": data.count(b"Lattice=")}


def freeze(root: Path, cycle: int) -> dict:
    """Freeze every collected branch round through cycle; missing branch labels are recorded, never substituted."""
    root = Path(root)
    rounds = []
    for c in range(1, cycle + 1):
        for branch in sorted((root / "hypotheses" / f"cycle-{c:03d}").glob("H*")):
            run = branch / "run"
            labelled, manifest = run / "al-labels/labelled.extxyz", run / "al-labels/manifest.json"
            if not labelled.is_file() or not manifest.is_file():
                rounds.append({"cycle": c, "branch": branch.name, "status": "no_labels", "frames": 0})
                continue
            meta = json.loads(manifest.read_text())
            frame_data = _file(labelled)
            if meta.get("labelled_sha256") and meta["labelled_sha256"] != frame_data["sha256"]:
                raise ValueError(f"{labelled}: hash disagrees with label manifest")
            manifest_data = _file(manifest)
            rounds.append({"cycle": c, "branch": branch.name, "status": "collected", "labelled": frame_data,
                           "manifest": manifest_data, "frames": frame_data["frames"]})
    payload = {"schema": "campaign-dft-pool/1", "through_cycle": cycle, "rounds": rounds,
               "frames": sum(r["frames"] for r in rounds)}
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    out = root / "hypotheses" / f"cycle-{cycle:03d}" / "pooled-labels"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "pool.json"
    if path.is_file():
        old = json.loads(path.read_text())
        if old != payload:
            raise ValueError(f"immutable pool already exists with different contents: {path}")
        return old
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return payload


def verify(path: Path) -> dict:
    payload = json.loads(Path(path).read_text())
    for row in payload["rounds"]:
        if row["status"] != "collected":
            continue
        for key in ("labelled", "manifest"):
            entry = row[key]
            actual = _file(Path(entry["path"]))
            if actual["sha256"] != entry["sha256"]:
                raise ValueError(f"pooled {key} changed after freeze: {entry['path']}")
    return payload


def builder_args(path: Path) -> list[str]:
    """Return repeatable engine builder args after verifying the frozen pool."""
    payload = verify(path)
    args = []
    for row in payload["rounds"]:
        if row["status"] != "collected" or row["frames"] == 0:
            continue
        args.extend(("--round", row["labelled"]["path"], row["manifest"]["path"]))
    if not args:
        raise ValueError(f"{path}: pool has no labelled frames")
    return args


def training_rounds(root: Path, through_cycle: int, *, starting_labelled: Path, starting_manifest: Path,
                    current_branch: str | None = None) -> list[str]:
    """Materialize immutable-source round views with one deterministic shared validation split."""
    root = Path(root)
    sources = [(Path(starting_labelled), Path(starting_manifest))]
    frozen_cycle = through_cycle if current_branch is None else through_cycle - 1
    if frozen_cycle > 0:
        frozen = verify(root / "hypotheses" / f"cycle-{frozen_cycle:03d}" / "pooled-labels/pool.json")
        sources.extend((Path(row["labelled"]["path"]), Path(row["manifest"]["path"]))
                       for row in frozen["rounds"] if row["status"] == "collected")
    if current_branch:
        current = root / "hypotheses" / f"cycle-{through_cycle:03d}" / current_branch / "run/al-labels"
        if (current / "labelled.extxyz").is_file() and (current / "manifest.json").is_file():
            sources.append((current / "labelled.extxyz", current / "manifest.json"))
    out = root / "hypotheses" / f"cycle-{through_cycle:03d}" / "training-rounds" / (current_branch or "pooled")
    out.mkdir(parents=True, exist_ok=True)
    rounds = []
    for index, (labelled, manifest) in enumerate(sources):
        if not labelled.is_file() or not manifest.is_file():
            raise ValueError(f"training round missing: {labelled} or {manifest}")
        round_dir = out / f"round-{index:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        frame_path = round_dir / "labelled.extxyz"
        manifest_path = round_dir / "manifest.json"
        if not frame_path.exists():
            frame_path.symlink_to(labelled.resolve())
        data = json.loads(manifest.read_text())
        for fid, row in data["frames"].items():
            row["set"] = "pool-validation" if int(hashlib.sha256((row.get("family", "") + ":" + fid).encode()).hexdigest()[:8], 16) % 10 == 0 else "pool-train"
        data["frames"] = data["frames"]
        tmp = manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, manifest_path)
        rounds.append(str(round_dir))
    if not rounds:
        raise ValueError("no labelled training rounds available")
    return rounds