"""Campaign-wide promoted HydraGNN model: same-split comparison, atomic pointer, retained history."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
from pathlib import Path

from .events import campaign_root, emit

REGISTRY = "models"


def _env_fields(path: Path) -> dict[str, str]:
    fields = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("export ") and "=" in line:
            key, value = line[7:].split("=", 1)
            fields[key] = value.strip("'\"")
    return fields


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def evaluate(model_dir: Path, checkpoint: str, frames_path: Path) -> dict:
    """Energy (meV/atom) and force (eV/A) RMSE of one model on labelled frames, with the AL mlip settings."""
    import numpy as np
    import yaml
    from ase.io import read
    from matsim_agents.backends.mlip.calculator import build_ensemble

    al = Path(__file__).resolve().parents[2] / "campaigns" / "w-alloy-lux" / "config" / "al.yaml"
    raw = yaml.safe_load(al.read_text())["mlip"]
    block = {k: v for k, v in raw.items() if k not in ("logdir", "ensemble_models", "checkpoint", "hydragnn_root")}
    block.update(logdir=str(model_dir), checkpoint=checkpoint, hydragnn_root=os.environ["HYDRAGNN_DIR"],
                 device=os.environ.get("MATSIM_EVAL_DEVICE", block.get("device", "cpu")))
    calc = build_ensemble(block)[0]
    de, df = [], []
    for ref in read(frames_path, index=":", format="extxyz"):
        e_ref, f_ref = ref.get_potential_energy(), ref.get_forces()
        atoms = ref.copy()
        atoms.calc = calc
        de.append((atoms.get_potential_energy() - e_ref) / len(atoms))
        df.append(np.ravel(atoms.get_forces() - f_ref))
    if not de:
        raise ValueError(f"{frames_path}: no comparison frames")
    return {"frames": len(de), "energy_rmse_meV_per_atom": float(np.sqrt(np.mean(np.square(de))) * 1000),
            "force_rmse_eV_per_A": float(np.sqrt(np.mean(np.square(np.concatenate(df)))))}


def score(metrics: dict, reference: dict) -> float:
    """Mean of energy and force RMSE, each relative to the incumbent's, so neither unit dominates."""
    return 0.5 * (metrics["energy_rmse_meV_per_atom"] / max(reference["energy_rmse_meV_per_atom"], 1e-12)
                  + metrics["force_rmse_eV_per_A"] / max(reference["force_rmse_eV_per_A"], 1e-12))


def _archive(registry: Path, model: Path, label: str) -> Path:
    """Copy a model directory into the archive once, read-only, with file checksums."""
    dest = registry / "archive" / label
    if not dest.exists():
        tmp = dest.with_name(dest.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        # The control beside a model-<name> is its fine-tune's non-magnetic initializer (stages/finetune.sh).
        for src in (model, model.parent / "model-ctl"):
            if src.is_dir() and not (tmp / src.name).exists():
                shutil.copytree(src, tmp / src.name, symlinks=False)
        sums = {str(p.relative_to(tmp)): _sha256(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
        (tmp / "SHA256SUMS.json").write_text(json.dumps(sums, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, dest)
        for p in dest.rglob("*"):
            if p.is_file():
                p.chmod(0o444)
    return dest / model.name


def _history(registry: Path, row: dict) -> None:
    from .jsonl import append_jsonl
    append_jsonl(registry / "history.jsonl", row)


def promote(output_dir: Path, candidate_env: Path, qualification: Path, *, comparison_frames: Path | None = None,
            baseline: Path | None = None, evaluator=evaluate) -> dict:
    """Promote a qualified candidate if it beats the incumbent on the same held-out frames.

    Every decision is appended to models/history.jsonl; every model that was ever current stays in models/archive."""
    root = campaign_root(output_dir)
    candidate_env, qualification = Path(candidate_env).resolve(), Path(qualification).resolve()
    record = json.loads(qualification.read_text())
    if not record.get("verdict", {}).get("passed"):
        raise ValueError("candidate qualification did not pass")
    fields = _env_fields(candidate_env)
    model = Path(fields.get("MATSIM_HYDRAGNN_LOGDIR", ""))
    checkpoint = fields.get("MATSIM_HYDRAGNN_CHECKPOINT", "ft_model.pk")
    if not model.is_dir() or not (model / checkpoint).is_file():
        raise ValueError("candidate env does not name an existing HydraGNN checkpoint")
    registry = root / REGISTRY
    (registry / "archive").mkdir(parents=True, exist_ok=True)
    pointer, meta = registry / "current-model.env", registry / "current-model.json"
    now = dt.datetime.now(dt.timezone.utc)
    previous = json.loads(meta.read_text()) if meta.is_file() else None
    decision = {"at": now.isoformat(), "candidate": str(model), "checkpoint_sha256": _sha256(model / checkpoint),
                "qualification": str(qualification), "comparison_frames": str(comparison_frames or "")}
    # With no promoted model yet, the campaign starting model is the incumbent.
    incumbent_model = Path(previous["archived_model"]) if previous else baseline
    incumbent_ckpt = previous["checkpoint"] if previous else "ft_model.pk"
    if incumbent_model is not None:
        if comparison_frames is None or not Path(comparison_frames).is_file():
            raise ValueError("promotion against an incumbent needs comparison_frames (held-out test frames)")
        incumbent = evaluator(incumbent_model, incumbent_ckpt, comparison_frames)
        candidate = evaluator(model, checkpoint, comparison_frames)
        decision.update(incumbent=incumbent, candidate_metrics=candidate, score=score(candidate, incumbent),
                        incumbent_model=str(incumbent_model))
        if decision["score"] >= 1.0:
            decision.update(promoted=False, reason="candidate does not beat the incumbent on the same held-out frames")
            _history(registry, decision)
            emit(root, "model_candidate_rejected", candidate=str(model), score=decision["score"])
            return decision
    archived = _archive(registry, model, f"{now:%Y%m%dT%H%M%SZ}-{decision['checkpoint_sha256'][:12]}")
    qual_copy = archived.parent / "qualification.json"
    shutil.copy2(qualification, qual_copy)
    row = {"promoted_at": now.isoformat(), "source_model": str(model), "archived_model": str(archived),
           "checkpoint": checkpoint, "checkpoint_sha256": decision["checkpoint_sha256"],
           "qualification": str(qual_copy), "model_sha256": record.get("model_sha256"),
           "previous": previous and previous["archived_model"]}
    # The pointer names the archived copy, so a later cleanup of the branch run cannot remove the live model.
    env_text = candidate_env.read_text().replace(str(model), str(archived))
    if str(archived) not in env_text:
        env_text += f"export MATSIM_HYDRAGNN_LOGDIR={archived}\n"
    for path, text in ((pointer, env_text), (meta, json.dumps(row, indent=2, sort_keys=True) + "\n")):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, path)
    decision.update(promoted=True, archived_model=str(archived))
    _history(registry, decision)
    emit(root, "model_promoted", model=str(archived), previous=row["previous"], score=decision.get("score"))
    return decision
