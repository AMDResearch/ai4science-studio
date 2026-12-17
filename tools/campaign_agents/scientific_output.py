"""Frozen scientific files and explicitly scoped screening evidence for a hypothesis cycle."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

STRUCTURE_SUFFIXES = {".extxyz", ".xyz", ".traj", ".cif", ".vasp"}
EVIDENCE_SUFFIXES = {
    ".json",
    ".jsonl",
    ".csv",
    ".yaml",
    ".yml",
    ".log",
    ".out",
    ".err",
    ".npz",
    ".npy",
    ".h5",
    ".hdf5",
}
SCRATCH_PARTS = {"tmp", "scratch", "__pycache__", ".git"}
AGENT_FILES = {
    "state.json",
    "jobs.json",
    "reviews.json",
    "events.jsonl",
    "job-records.jsonl",
    "ledger.jsonl",
    "ops-digest.json",
}
ARTIFACT_SUFFIXES = {".pk", ".pt", ".pth", ".model"}
DFT_FILES = {
    "pw.in",
    "pw.out",
    "result.json",
    "outcome.json",
    "qe_checkpoint.json",
    "INCAR",
    "POSCAR",
    "CONTCAR",
    "KPOINTS",
    "OUTCAR",
    "OSZICAR",
    "vasprun.xml",
}
SECRET = re.compile(
    r"(?i)((?:[\w-]*(?:token|password|secret|api[_-]?key)[\w-]*)[\"']?\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;}]+)"
)
STRUCTURE_KEYS = {
    "structure_path",
    "optimized_structure_path",
    "final_structure_path",
    "initial_structure_path",
    "structure_file",
}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _references(value, location=""):
    if isinstance(value, dict):
        references = {
            key: item
            for key, item in value.items()
            if key in STRUCTURE_KEYS and isinstance(item, str)
        }
        if references:
            yield location or "/", references, value
        for key, item in value.items():
            yield from _references(item, location + "/" + str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _references(item, location + "/" + str(index))


def _selected(path: Path, run: Path) -> bool:
    relative = path.relative_to(run)
    if not path.is_file() or path.is_symlink():
        return False
    if any(part in SCRATCH_PARTS or part.endswith(".save") for part in relative.parts):
        return False
    if any(parent.is_symlink() for parent in path.parents if run in parent.parents):
        return False
    if "agents" in relative.parts:
        return (
            path.name in AGENT_FILES
            or "stage-logs" in relative.parts
            or "reviews" in relative.parts
        )
    if "dft_attempts" in relative.parts:
        return path.name in DFT_FILES or path.name.startswith("pw.out.seg")
    return (
        path.suffix.lower()
        in STRUCTURE_SUFFIXES | EVIDENCE_SUFFIXES | ARTIFACT_SUFFIXES
    )


def _sanitize(value):
    if isinstance(value, dict):
        return {
            key: "[REDACTED]"
            if re.search(r"(?i)token|password|secret|api[_-]?key", str(key))
            else _sanitize(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, str):
        return SECRET.sub(r"\1[REDACTED]", value)
    return value


def _metric_rows(value, pointer=""):
    if isinstance(value, dict):
        for key, item in value.items():
            location = pointer + "/" + str(key)
            if item is None or isinstance(item, (int, float, bool)):
                yield {
                    "property": str(key),
                    "value": item,
                    "json_pointer": location,
                    "units": value.get("units"),
                    "context": _sanitize(value),
                }
            elif isinstance(item, (dict, list)):
                yield from _metric_rows(item, location)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _metric_rows(item, pointer + "/" + str(index))


def _write_comparison_index(root: Path) -> None:
    rows = []
    for manifest_path in sorted(
        (root / "hypotheses").glob("cycle-*/scientific-output/**/manifest.json")
    ):
        manifest = json.loads(manifest_path.read_text())
        if "cycle" not in manifest or "files" not in manifest:
            continue
        for branch, payload in manifest.get("branch_screening_evidence", {}).items():
            for metric in _metric_rows(payload):
                rows.append(
                    {
                        "cycle": manifest["cycle"],
                        "branch": branch,
                        "scope": "branch",
                        "snapshot": str(manifest_path.relative_to(root)),
                        "source": "branch_screening_evidence",
                        **metric,
                    }
                )
        for record in manifest["files"]:
            if not record["source_path"].endswith(".json"):
                continue
            path = (
                root / record["registry_path"]
                if "registry_path" in record
                else manifest_path.parent / record["archive_path"]
            )
            try:
                payload = json.loads(path.read_text())
            except (ValueError, UnicodeDecodeError):
                continue
            for metric in _metric_rows(payload):
                rows.append(
                    {
                        "cycle": manifest["cycle"],
                        "branch": record["branch"],
                        "scope": "evidence_record",
                        "snapshot": str(manifest_path.relative_to(root)),
                        "source": record["source_path"],
                        "evidence_sha256": record["sha256"],
                        **metric,
                    }
                )
    path = root / "scientific-output-index.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"schema": "ai4s-evidence-index/1", "rows": rows}, indent=2) + "\n"
    )
    os.replace(temporary, path)


def freeze_cycle(root: Path, cycle: int, branch_scores: dict) -> Path:
    """Freeze versioned scientific evidence and verify previously archived bundles."""
    root = Path(root)
    campaign_records = sorted(
        path for path in (root / "agents").rglob("*") if _selected(path, root)
    )
    cycle_root = root / "hypotheses" / f"cycle-{cycle:03d}"
    destination = cycle_root / "scientific-output"
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        manifests = [
            manifest_path,
            *sorted(destination.glob("supplement-*/manifest.json")),
        ]
        known = {}
        for previous in manifests:
            manifest = json.loads(previous.read_text())
            for record in manifest["files"]:
                path = (
                    root / record["registry_path"]
                    if "registry_path" in record
                    else previous.parent / record["archive_path"]
                )
                if _sha(path) != record["sha256"]:
                    raise ValueError(
                        f"Scientific output checksum mismatch: {record['archive_path']}"
                    )
                known[(record["branch"], record["source_path"])] = record.get(
                    "source_sha256", record["sha256"]
                )
        changed = any(
            known.get((branch.name, path.relative_to(branch / "run").as_posix()))
            != _sha(path)
            for branch in sorted(cycle_root.glob("H*"))
            if (branch / "run").is_dir()
            for path in (branch / "run").rglob("*")
            if _selected(path, branch / "run")
        )
        changed = changed or any(
            known.get((None, path.relative_to(root).as_posix())) != _sha(path)
            for path in campaign_records
        )
        if not changed and manifest["branch_screening_evidence"] == _sanitize(
            branch_scores
        ):
            _write_comparison_index(root)
            return manifests[-1]
        destination = destination / f"supplement-{len(manifests):04d}"
    temporary = Path(tempfile.mkdtemp(prefix=".scientific-output-", dir=cycle_root))
    try:
        files, links, missing = [], [], []
        for path in campaign_records:
            relative = path.relative_to(root)
            source_hash = _sha(path)
            target = temporary / "campaign" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            text = path.read_text(errors="replace")
            if path.suffix == ".json":
                try:
                    text = json.dumps(_sanitize(json.loads(text)), indent=2) + "\n"
                except ValueError:
                    text = SECRET.sub(r"\1[REDACTED]", text)
            else:
                text = SECRET.sub(r"\1[REDACTED]", text)
            target.write_text(text)
            if _sha(path) != source_hash:
                raise ValueError(f"Campaign evidence changed during archive: {path}")
            files.append({
                "branch": None,
                "source_path": relative.as_posix(),
                "archive_path": target.relative_to(temporary).as_posix(),
                "sha256": _sha(target),
                "source_sha256": source_hash,
                "sanitized": True,
                "bytes": target.stat().st_size,
                "kind": "operational_evidence",
            })
        for branch in sorted(cycle_root.glob("H*")):
            run = branch / "run"
            if not run.is_dir():
                continue
            indexed = {}
            evidence = []
            for path in sorted(run.rglob("*")):
                relative = path.relative_to(run)
                if not _selected(path, run):
                    continue
                archive_path = Path("branches") / branch.name / relative
                target = temporary / archive_path
                target.parent.mkdir(parents=True, exist_ok=True)
                source_hash = _sha(path)
                text_format = path.suffix.lower() in {
                    ".json",
                    ".jsonl",
                    ".csv",
                    ".yaml",
                    ".yml",
                    ".log",
                    ".out",
                    ".err",
                }
                if text_format:
                    text = path.read_text(errors="replace")
                    if path.suffix.lower() == ".json":
                        try:
                            text = (
                                json.dumps(_sanitize(json.loads(text)), indent=2) + "\n"
                            )
                        except ValueError:
                            text = SECRET.sub(r"\1[REDACTED]", text)
                    else:
                        text = SECRET.sub(r"\1[REDACTED]", text)
                    target.write_text(text)
                else:
                    shutil.copy2(path, target)
                if _sha(path) != source_hash:
                    raise ValueError(
                        f"Scientific output changed during archive: {path}"
                    )
                record = {
                    "branch": branch.name,
                    "source_path": relative.as_posix(),
                    "archive_path": archive_path.as_posix(),
                    "sha256": _sha(target),
                    "source_sha256": source_hash,
                    "sanitized": text_format,
                    "bytes": target.stat().st_size,
                    "kind": "structure"
                    if path.suffix.lower() in STRUCTURE_SUFFIXES
                    else "evidence",
                }
                files.append(record)
                indexed[path.resolve()] = record
                if (
                    path.suffix.lower() in ARTIFACT_SUFFIXES
                    or "dft_attempts" in relative.parts
                ):
                    registry = (
                        root / "scientific-artifacts" / "sha256" / record["sha256"]
                    )
                    registry.parent.mkdir(parents=True, exist_ok=True)
                    if registry.exists():
                        if _sha(registry) != record["sha256"]:
                            raise ValueError(
                                f"Artifact registry checksum mismatch: {registry}"
                            )
                    else:
                        pending = registry.with_name(registry.name + ".tmp")
                        shutil.copy2(target, pending)
                        os.replace(pending, registry)
                    record["registry_path"] = str(registry.relative_to(root))
                    target.unlink()
                if path.suffix == ".json" and "registry_path" not in record:
                    evidence.append((path, record))
            for path, record in evidence:
                try:
                    payload = json.loads(
                        (temporary / record["archive_path"]).read_text()
                    )
                except (ValueError, UnicodeDecodeError):
                    continue
                for pointer, references, metrics in _references(payload):
                    resolved = {}
                    for key, reference in references.items():
                        reference_path = Path(reference)
                        choices = (
                            [reference_path]
                            if reference_path.is_absolute()
                            else [
                                path.parent / reference_path,
                                run / reference_path,
                                Path(root) / reference_path,
                            ]
                        )
                        match = next(
                            (
                                indexed[choice.resolve()]
                                for choice in choices
                                if choice.resolve() in indexed
                                and indexed[choice.resolve()]["kind"] == "structure"
                            ),
                            None,
                        )
                        if match:
                            resolved[key] = match["archive_path"]
                        else:
                            missing.append(
                                {
                                    "branch": branch.name,
                                    "evidence": record["archive_path"],
                                    "pointer": pointer,
                                    "key": key,
                                    "reference": reference,
                                }
                            )
                    if resolved:
                        links.append(
                            {
                                "branch": branch.name,
                                "evidence": record["archive_path"],
                                "json_pointer": pointer,
                                "structures": resolved,
                                "figures_of_merit_record": metrics,
                            }
                        )
        manifest = {
            "schema": "ai4s-cycle-scientific-output/1",
            "cycle": cycle,
            "files": files,
            "structure_metric_links": links,
            "unresolved_structure_references": missing,
            "branch_screening_evidence": _sanitize(branch_scores),
            "metric_scope": "Branch scores are not per-structure measurements. Explicit result references define structure links.",
            "limitations": [
                "Transient or never-written structures cannot be recovered.",
                "QE wavefunctions and restart scratch are excluded; model/DFT registry paths require the whole run root.",
                "Redaction is best-effort; operational logs should never contain credentials.",
            ],
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
        os.rename(temporary, destination)
        _write_comparison_index(root)
        return destination / "manifest.json"
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
