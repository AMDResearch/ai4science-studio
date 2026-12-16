"""Frozen scientific files and explicitly scoped screening evidence for a hypothesis cycle."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


STRUCTURE_SUFFIXES = {".extxyz", ".xyz", ".traj", ".cif", ".vasp"}
EVIDENCE_SUFFIXES = {".json", ".jsonl", ".csv", ".yaml", ".yml"}
SCRATCH_PARTS = {"tmp", "scratch", "__pycache__", ".git", "dft_attempts"}
STRUCTURE_KEYS = {"structure_path", "optimized_structure_path", "final_structure_path",
                  "initial_structure_path", "structure_file"}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _references(value, location=""):
    if isinstance(value, dict):
        references = {key: item for key, item in value.items()
                      if key in STRUCTURE_KEYS and isinstance(item, str)}
        if references:
            yield location or "/", references, value
        for key, item in value.items():
            yield from _references(item, location + "/" + str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _references(item, location + "/" + str(index))


def freeze_cycle(root: Path, cycle: int, branch_scores: dict) -> Path:
    """Copy scientific outputs once; verify existing bundles rather than overwriting them."""
    cycle_root = Path(root) / "hypotheses" / f"cycle-{cycle:03d}"
    destination = cycle_root / "scientific-output"
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for record in manifest["files"]:
            if _sha(destination / record["archive_path"]) != record["sha256"]:
                raise ValueError(f"Scientific output checksum mismatch: {record['archive_path']}")
        return manifest_path
    temporary = Path(tempfile.mkdtemp(prefix=".scientific-output-", dir=cycle_root))
    try:
        files, links, missing = [], [], []
        for branch in sorted(cycle_root.glob("H*")):
            run = branch / "run"
            if not run.is_dir():
                continue
            indexed = {}
            evidence = []
            for path in sorted(run.rglob("*")):
                relative = path.relative_to(run)
                if any(part in SCRATCH_PARTS or part.endswith(".save") for part in relative.parts):
                    continue
                if "agents" in relative.parts:
                    continue
                if path.suffix.lower() not in STRUCTURE_SUFFIXES | EVIDENCE_SUFFIXES:
                    continue
                if not path.is_file() or path.is_symlink() or any(
                    parent.is_symlink() for parent in path.parents if parent != run and run in parent.parents
                ):
                    continue
                archive_path = Path("branches") / branch.name / relative
                target = temporary / archive_path
                target.parent.mkdir(parents=True, exist_ok=True)
                source_hash = _sha(path)
                shutil.copy2(path, target)
                if _sha(target) != source_hash or _sha(path) != source_hash:
                    raise ValueError(f"Scientific output changed during archive: {path}")
                record = {"branch": branch.name, "source_path": relative.as_posix(),
                          "archive_path": archive_path.as_posix(), "sha256": source_hash,
                          "bytes": target.stat().st_size,
                          "kind": "structure" if path.suffix.lower() in STRUCTURE_SUFFIXES else "evidence"}
                files.append(record)
                indexed[path.resolve()] = record
                if path.suffix == ".json":
                    evidence.append((path, record))
            for path, record in evidence:
                try:
                    payload = json.loads((temporary / record["archive_path"]).read_text())
                except (ValueError, UnicodeDecodeError):
                    continue
                for pointer, references, metrics in _references(payload):
                    resolved = {}
                    for key, reference in references.items():
                        reference_path = Path(reference)
                        choices = [reference_path] if reference_path.is_absolute() else [
                            path.parent / reference_path, run / reference_path,
                            Path(root) / reference_path]
                        match = next((indexed[choice.resolve()] for choice in choices
                                      if choice.resolve() in indexed and indexed[choice.resolve()]["kind"] == "structure"), None)
                        if match:
                            resolved[key] = match["archive_path"]
                        else:
                            missing.append({"branch": branch.name, "evidence": record["archive_path"],
                                            "pointer": pointer, "key": key, "reference": reference})
                    if resolved:
                        links.append({"branch": branch.name, "evidence": record["archive_path"],
                                      "json_pointer": pointer, "structures": resolved,
                                      "figures_of_merit_record": metrics})
        manifest = {"schema": "ai4s-cycle-scientific-output/1", "cycle": cycle,
                    "files": files, "structure_metric_links": links,
                    "unresolved_structure_references": missing,
                    "branch_screening_evidence": branch_scores,
                    "metric_scope": "Branch scores are not per-structure measurements. Explicit result references define structure links.",
                    "limitations": ["Transient or never-written structures cannot be recovered.",
                                    "Raw QE scratch and model checkpoint binaries are not copied."]}
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        os.rename(temporary, destination)
        return manifest_path
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)