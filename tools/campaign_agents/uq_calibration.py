"""Uncertainty calibration of the AL ensemble (owner rules, 2026-12-08).

1. Fixed accuracy target: label any frame whose per-frame force MAE is expected above AL_TARGET_FORCE_ERR
   (0.02 eV/A, config/al.yaml vars). Never changed to save DFT.
2. Each time the ensemble is retrained (new model hashes), calibrate the disagreement-to-error relation on held-out
   labels with the engine's calibrate_uncertainty and set AL_MIN_UNC to the disagreement level that corresponds to the
   target. The record (OUTPUT_DIR/agents/uq-calibration/<hash>.json) holds the level and the ensemble's model hashes;
   ensemble-uq.env exports AL_MIN_UNC for the AL run (env wins over the al.yaml default).
3. Every cycle, check the relation on the cycle's new labels (scored before retraining). If disagreement under-predicts
   the error, the record is marked stale and the next AL cycle is refused until it is recalibrated.

The level is computed from labels only; no budget or label count enters it. Before the first calibration of a new
ensemble (its first cycle) AL_MIN_UNC is the al.yaml starting value, equal to the target.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

RE_VAR = re.compile(r'^\s*(AL_[A-Z_]+):\s*"([^"]*)"', re.M)


def al_vars(al_yaml: Path) -> dict[str, str]:
    return dict(RE_VAR.findall(Path(al_yaml).read_text()))


def target_from(al_yaml: Path) -> float:
    value = al_vars(al_yaml).get("AL_TARGET_FORCE_ERR")
    if value is None:
        raise ValueError(f"{al_yaml}: vars.AL_TARGET_FORCE_ERR is not set")
    return float(value)


def ensemble_hash(model_dirs: list[Path], checkpoint: str) -> tuple[str, list[dict]]:
    members = []
    for d in model_dirs:
        ck = Path(d) / checkpoint
        members.append({"logdir": str(Path(d).resolve()), "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest()})
    digest = hashlib.sha256(json.dumps([m["checkpoint_sha256"] for m in members]).encode()).hexdigest()[:16]
    return digest, members


MAX_MISSED = 0.10  # at most 10 % of the frames whose error exceeds the target may fall below AL_MIN_UNC
MIN_ABOVE_TARGET = 10  # fewer held-out frames above the target than this cannot set a level


def calibrate(scores, errors, *, target: float, partition: str, max_missed: float = MAX_MISSED) -> dict:
    """Engine relation report plus the level for the target: the highest disagreement threshold that still selects at
    least (1 - max_missed) of the held-out frames whose real error exceeds the target."""
    from matsim_agents.workflows.active_learning.uncertainty import calibrate_uncertainty  # engine at the pin

    report = calibrate_uncertainty(scores, errors, error_threshold=target, partition=partition)
    bad = sorted(float(s) for s, e in zip(scores, errors) if e > target)
    level = None
    if len(bad) >= MIN_ABOVE_TARGET:
        level = bad[int(max_missed * len(bad))]  # frames strictly below it: at most max_missed of them
    report.update(min_unc_for_target=level, n_above_target=len(bad), max_missed_fraction=max_missed,
                  level_rule="highest threshold with recall >= 1 - max_missed on held-out frames above the target")
    return report


def under_predicts(scores, errors, *, target: float, threshold: float, max_missed: float = MAX_MISSED) -> dict:
    """Rule 3: of the new labels whose real error exceeds the target, the fraction the threshold would have skipped."""
    bad = [(s, e) for s, e in zip(scores, errors) if e > target]
    missed = [s for s, _ in bad if s < threshold]
    frac = len(missed) / len(bad) if bad else 0.0
    return {"n_new_labels": len(scores), "n_above_target": len(bad), "n_missed": len(missed), "threshold": threshold,
            "missed_fraction": frac, "max_missed_fraction": max_missed, "under_predicts": frac > max_missed}


class Store:
    def __init__(self, output_dir: Path):
        self.root = Path(output_dir) / "agents" / "uq-calibration"

    def path(self, digest: str) -> Path:
        return self.root / f"{digest}.json"

    def load(self, digest: str) -> dict:
        return json.loads(self.path(digest).read_text())

    def save(self, digest: str, members: list[dict], target: float, report: dict) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        rec = {"ensemble_hash": digest, "members": members, "target_force_err_eV_per_A": target,
               "min_unc_eV_per_A": report["min_unc_for_target"],
               "calibrated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "stale": False, "checks": [], "calibration": report}
        self.path(digest).write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        if rec["min_unc_eV_per_A"] is not None:
            (self.root / "ensemble-uq.env").write_text(
                f"# Written by campaign_agents uq calibrate: ensemble {digest}, target {target} eV/A.\n"
                f"export AL_ENSEMBLE_HASH={digest}\nexport AL_MIN_UNC={rec['min_unc_eV_per_A']:.6g}\n"
            )
        return rec

    def add_check(self, digest: str, check: dict) -> dict:
        rec = self.load(digest)
        rec["checks"].append({**check, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
        if check["under_predicts"]:
            rec["stale"] = True
        self.path(digest).write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        return rec

    def gate(self, digest: str) -> tuple[bool, str]:
        """May the next AL cycle of this ensemble run with the calibrated AL_MIN_UNC? (rules 2 and 3)."""
        if not self.path(digest).is_file():
            return False, f"ensemble {digest} is not calibrated: run `uq calibrate` on held-out labels first"
        rec = self.load(digest)
        if rec["stale"]:
            return False, f"ensemble {digest}: disagreement under-predicted the error on new labels; recalibrate"
        if rec["min_unc_eV_per_A"] is None:
            return False, (f"ensemble {digest}: no disagreement level flags errors above the target "
                           f"({rec['target_force_err_eV_per_A']} eV/A); the ensemble does not rank its errors")
        return True, f"ensemble {digest}: AL_MIN_UNC {rec['min_unc_eV_per_A']:.4g} eV/A for target {rec['target_force_err_eV_per_A']}"
