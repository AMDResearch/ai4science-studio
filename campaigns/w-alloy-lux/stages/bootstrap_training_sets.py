#!/usr/bin/env python3
"""Write one bootstrap training set per ensemble member from a finetune_training_set.py output.

Usage: bootstrap_training_sets.py DATA_DIR N_MEMBERS OUT_DIR

Resampling is by structure, not by frame: frames of one structure (the frame_id without its
trailing state, e.g. the eos/strain/rattle and nm/fm/afm variants of r0-bin-W27Cr27-sqs01) are
drawn together, because near-duplicate frames split across members would hide the spread.
Member 0 keeps the full training set (the reference member); members 1..N-1 draw the structure
groups with replacement (seed = member index). validation.extxyz, references/ and the other
files are shared symlinks, so every member is scored on the same held-out structures.
"""
import collections
import hashlib
import json
import pathlib
import random
import re
import sys

from ase.io import read, write

STATE_SUFFIX = re.compile(r"-(eq|eos-[mp]\d+|strain-[a-z]+-[mp]\d+|rat\d+)?-?(nm|fm|afm)$")


def group_key(frame_id: str) -> str:
    return STATE_SUFFIX.sub("", frame_id)


def main(data: str, n: str, out: str) -> int:
    data_dir, out_dir, n_members = pathlib.Path(data).resolve(), pathlib.Path(out), int(n)
    if n_members < 2:
        sys.exit("N_MEMBERS must be at least 2")
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"refusing to overwrite {out_dir}", file=sys.stderr)
        return 2
    frames = read(data_dir / "train.extxyz", index=":")
    groups = collections.defaultdict(list)
    for atoms in frames:
        groups[group_key(atoms.info["frame_id"])].append(atoms)
    keys = sorted(groups)
    report = {
        "source": str(data_dir),
        "source_sha256": hashlib.sha256((data_dir / "train.extxyz").read_bytes()).hexdigest(),
        "validation_sha256": hashlib.sha256((data_dir / "validation.extxyz").read_bytes()).hexdigest(),
        "n_frames": len(frames), "n_groups": len(keys), "members": [],
    }
    for m in range(n_members):
        mdir = out_dir / f"member-{m}"
        mdir.mkdir(parents=True)
        for item in data_dir.iterdir():
            if item.name not in ("train.extxyz", "train.extxyz.manifest.json"):
                (mdir / item.name).symlink_to(item)
        if m == 0:
            (mdir / "train.extxyz").symlink_to(data_dir / "train.extxyz")
            (mdir / "train.extxyz.manifest.json").symlink_to(data_dir / "train.extxyz.manifest.json")
            report["members"].append({"member": 0, "resampled": False, "n_frames": len(frames)})
            continue
        rng = random.Random(m)
        drawn = [rng.choice(keys) for _ in keys]
        picked = [a for k in drawn for a in groups[k]]
        write(mdir / "train.extxyz", picked, format="extxyz")
        # The engine checks the sidecar's sha256 against train.extxyz; same DFT method, new file.
        sidecar = json.loads((data_dir / "train.extxyz.manifest.json").read_text())
        sidecar.update(
            path=str((mdir / "train.extxyz").resolve()),
            sha256=hashlib.sha256((mdir / "train.extxyz").read_bytes()).hexdigest(),
            bootstrap={"source_sha256": sidecar["sha256"], "member": m, "seed": m, "group_key": STATE_SUFFIX.pattern},
        )
        (mdir / "train.extxyz.manifest.json").write_text(json.dumps(sidecar, indent=2) + "\n")
        report["members"].append(
            {"member": m, "resampled": True, "seed": m, "n_frames": len(picked), "n_unique_groups": len(set(drawn))}
        )
    (out_dir / "bootstrap.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{n_members} members from {len(frames)} frames in {len(keys)} structure groups: {out_dir}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
