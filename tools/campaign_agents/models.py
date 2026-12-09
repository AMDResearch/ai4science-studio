"""Campaign-wide promoted HydraGNN pointer and immutable promotion history."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
from pathlib import Path

from .events import campaign_root, emit


def promote(output_dir: Path, candidate_env: Path, qualification: Path) -> dict:
    root = campaign_root(output_dir)
    candidate_env, qualification = Path(candidate_env).resolve(), Path(qualification).resolve()
    record = json.loads(qualification.read_text())
    if not record.get("verdict", {}).get("passed"):
        raise ValueError("candidate qualification did not pass")
    fields = {}
    for line in candidate_env.read_text().splitlines():
        if line.startswith("export ") and "=" in line:
            key, value = line[7:].split("=", 1)
            fields[key] = value.strip("'\"")
    model = Path(fields.get("MATSIM_HYDRAGNN_LOGDIR", ""))
    checkpoint = fields.get("MATSIM_HYDRAGNN_CHECKPOINT", "ft_model.pk")
    if not model.is_dir() or not (model / checkpoint).is_file():
        raise ValueError("candidate env does not name an existing HydraGNN checkpoint")
    log = model.parent / "train-mag.log"
    match = re.search(r"Best epoch \d+/\d+: val=([0-9.eE+-]+)", log.read_text(errors="replace")) if log.is_file() else None
    if not match:
        raise ValueError("candidate has no comparable best validation loss in train-mag.log")
    metric = float(match.group(1))
    registry = root / "models"
    archive = registry / "archive"
    registry.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)
    pointer = registry / "current-model.env"
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    previous = None
    if pointer.is_file():
        previous = json.loads((registry / "current-model.json").read_text())
        if metric >= float(previous["best_val_loss"]):
            row = {"promoted": False, "reason": "candidate did not improve best validation loss",
                   "best_val_loss": metric, "incumbent_val_loss": previous["best_val_loss"],
                   "model_dir": str(model)}
            emit(root, "model_candidate_rejected", **row)
            return row
        shutil.copy2(pointer, archive / f"{now}-previous-model.env")
        (archive / f"{now}-previous-model.json").write_text(json.dumps(previous, indent=2, sort_keys=True) + "\n")
        prior_record = Path(previous["qualification"])
        if prior_record.is_file():
            shutil.copy2(prior_record, archive / f"{now}-previous-qualification.json")
    row = {"promoted_at": dt.datetime.now(dt.timezone.utc).isoformat(), "model_dir": str(model),
           "checkpoint": checkpoint, "qualification": str(qualification),
           "model_sha256": record.get("model_sha256"), "best_val_loss": metric, "previous": previous}
    tmp = pointer.with_suffix(".tmp")
    shutil.copyfile(candidate_env, tmp)
    os.replace(tmp, pointer)
    meta = registry / "current-model.json"
    tmp_meta = meta.with_suffix(".tmp")
    tmp_meta.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_meta, meta)
    row["promoted"] = True
    emit(root, "model_promoted", model_dir=str(model), qualification=str(qualification), best_val_loss=metric,
         previous=previous)
    return row