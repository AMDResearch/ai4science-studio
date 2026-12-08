"""Uncertainty check of the AL ensemble. AL_MIN_UNC is FIXED at 0.02 eV/A (owner, 2026-12-08): nothing here sets it.

Per ensemble (checkpoint hashes), `uq calibrate` measures on held-out labels (engine calibrate_uncertainty) how well the
ensemble disagreement ranks the real force error, and how many frames with an error above AL_TARGET_FORCE_ERR the fixed
threshold would skip. `uq check` repeats that on every cycle's new labels (scored before retraining). If the fixed
threshold skips more than MAX_MISSED of those frames, the record is marked failed and the next AL cycle of that ensemble
is refused and reported to the owner. The threshold is never changed.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

FIXED_MIN_UNC = 0.02  # eV/A, owner decision 2026-12-08: fixed, never derived or changed
MAX_MISSED = 0.10  # the fixed threshold may skip at most 10 % of the frames whose error exceeds the target
RE_VAR = re.compile(r'^\s*(AL_[A-Z_]+):\s*"([^"]*)"', re.M)


def al_vars(al_yaml: Path) -> dict[str, str]:
    return dict(RE_VAR.findall(Path(al_yaml).read_text()))


def target_from(al_yaml: Path) -> float:
    v = al_vars(al_yaml)
    if float(v.get("AL_MIN_UNC", "nan")) != FIXED_MIN_UNC:
        raise ValueError(f"{al_yaml}: AL_MIN_UNC must be {FIXED_MIN_UNC} (owner decision)")
    if "AL_TARGET_FORCE_ERR" not in v:
        raise ValueError(f"{al_yaml}: vars.AL_TARGET_FORCE_ERR is not set")
    return float(v["AL_TARGET_FORCE_ERR"])


def ensemble_hash(model_dirs: list[Path], checkpoint: str) -> tuple[str, list[dict]]:
    members = []
    for d in model_dirs:
        ck = Path(d) / checkpoint
        members.append({"logdir": str(Path(d).resolve()), "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest()})
    digest = hashlib.sha256(json.dumps([m["checkpoint_sha256"] for m in members]).encode()).hexdigest()[:16]
    return digest, members


def missed(scores, errors, *, target: float, max_missed: float = MAX_MISSED) -> dict:
    """Of the labels whose real error exceeds the target, the fraction the fixed threshold would have skipped."""
    bad = [s for s, e in zip(scores, errors) if e > target]
    n_missed = sum(1 for s in bad if s < FIXED_MIN_UNC)
    frac = n_missed / len(bad) if bad else 0.0
    return {"n_labels": len(scores), "n_above_target": len(bad), "n_missed": n_missed, "threshold": FIXED_MIN_UNC,
            "missed_fraction": frac, "max_missed_fraction": max_missed, "fails": frac > max_missed}


def calibrate(scores, errors, *, target: float, partition: str) -> dict:
    from matsim_agents.workflows.active_learning.uncertainty import calibrate_uncertainty  # engine at the pin

    report = calibrate_uncertainty(scores, errors, error_threshold=target, partition=partition)
    report["fixed_threshold_check"] = missed(scores, errors, target=target)
    return report


class Store:
    def __init__(self, output_dir: Path):
        self.root = Path(output_dir) / "agents" / "uq-calibration"

    def path(self, digest: str) -> Path:
        return self.root / f"{digest}.json"

    def load(self, digest: str) -> dict:
        return json.loads(self.path(digest).read_text())

    def _write(self, rec: dict) -> dict:
        self.path(rec["ensemble_hash"]).write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        return rec

    def save(self, digest: str, members: list[dict], target: float, report: dict) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        return self._write({
            "ensemble_hash": digest, "members": members, "target_force_err_eV_per_A": target,
            "min_unc_eV_per_A": FIXED_MIN_UNC,
            "calibrated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "failed": report["fixed_threshold_check"]["fails"], "checks": [], "calibration": report,
        })

    def add_check(self, digest: str, check: dict) -> dict:
        rec = self.load(digest)
        rec["checks"].append({**check, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
        rec["failed"] = rec["failed"] or check["fails"]
        return self._write(rec)

    def gate(self, digest: str) -> tuple[bool, str]:
        """May the next AL cycle of this ensemble run with the fixed AL_MIN_UNC?"""
        if not self.path(digest).is_file():
            return False, f"ensemble {digest} is not checked: run `uq calibrate` on held-out labels first"
        rec = self.load(digest)
        if rec["failed"]:
            return False, (f"ensemble {digest}: the fixed AL_MIN_UNC {FIXED_MIN_UNC} eV/A skips more than "
                           f"{MAX_MISSED:.0%} of frames with force error above {rec['target_force_err_eV_per_A']} eV/A; "
                           "cycle refused, owner decides (the threshold is not changed)")
        return True, f"ensemble {digest}: fixed AL_MIN_UNC {FIXED_MIN_UNC} eV/A passes the check"
