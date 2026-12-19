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


TEST_MAX_FRAMES = 400


def split_of(fid: str, row: dict) -> str:
    """Deterministic role of a frame: elemental reference frames always train; else 10% validation, 10% test."""
    if row.get("family") == "el" or row.get("training") is False:
        return "pool-train"
    bucket = int(hashlib.sha256(fid.encode()).hexdigest()[:8], 16) % 10
    return {0: "pool-validation", 1: "pool-test"}.get(bucket, "pool-train")


def training_rounds(root: Path, through_cycle: int, *, starting_labelled: Path, starting_manifest: Path,
                    current_branch: str | None = None, view: str | None = None) -> list[str]:
    """Round views for the engine builder: the starting round, the frozen pool of earlier cycles (all branches) and,
    for a branch, only its own current-cycle labels. Test frames are never training data; they go to test.extxyz."""
    from ase.io import read, write

    root = Path(root)
    sources = [(Path(starting_labelled), Path(starting_manifest))]
    frozen_cycle = through_cycle if current_branch is None else through_cycle - 1
    if frozen_cycle > 0:
        frozen = verify(root / "hypotheses" / f"cycle-{frozen_cycle:03d}" / "pooled-labels/pool.json")
        sources.extend((Path(row["labelled"]["path"]), Path(row["manifest"]["path"]))
                       for row in frozen["rounds"] if row["status"] == "collected" and row["frames"] > 0)
    if current_branch:
        current = root / "hypotheses" / f"cycle-{through_cycle:03d}" / current_branch / "run/al-labels"
        if ((current / "labelled.extxyz").is_file() and (current / "labelled.extxyz").stat().st_size
            and (current / "manifest.json").is_file()):
            sources.append((current / "labelled.extxyz", current / "manifest.json"))
    # One view per consumer: branches tick concurrently and must never write the same files.
    out = root / "training-rounds" / f"through-cycle-{through_cycle:03d}" / (view or current_branch or "pooled")
    out.mkdir(parents=True, exist_ok=True)
    rounds, test_ids = [], {}
    for index, (labelled, manifest) in enumerate(sources):
        if not labelled.is_file() or not manifest.is_file():
            raise ValueError(f"training round missing: {labelled} or {manifest}")
        round_dir = out / f"round-{index:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        frame_path = round_dir / "labelled.extxyz"
        if not frame_path.is_symlink():
            link = round_dir / f".labelled.{os.getpid()}"
            link.unlink(missing_ok=True)
            link.symlink_to(labelled.resolve())
            os.replace(link, frame_path)
        data = json.loads(manifest.read_text())
        for fid, row in data["frames"].items():
            role = split_of(fid, row)
            row["set"] = role
            if role == "pool-test":
                row["training"] = False
                test_ids[fid] = labelled
        tmp = round_dir / f"manifest.json.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, round_dir / "manifest.json")
        rounds.append(str(round_dir))
    keep = set(sorted(test_ids, key=lambda f: hashlib.sha256(f.encode()).hexdigest())[:TEST_MAX_FRAMES])
    test = [a for path in dict.fromkeys(test_ids.values())
            for a in read(path, index=":", format="extxyz") if a.info.get("frame_id") in keep]
    if test:
        tmp = out / f"test.extxyz.{os.getpid()}.tmp"
        write(tmp, test, format="extxyz")
        os.replace(tmp, out / "test.extxyz")
    return rounds


def test_frames(root: Path, through_cycle: int) -> Path:
    return Path(root) / "training-rounds" / f"through-cycle-{through_cycle:03d}" / "pooled" / "test.extxyz"
