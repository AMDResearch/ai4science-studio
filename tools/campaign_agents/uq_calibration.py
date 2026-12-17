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
import math
import re
from pathlib import Path

from . import approvals
from .agent_log import AgentLog

MONITORS = ["ensemble disagreement vs the real DFT force error on labelled frames",
            "frames with error above AL_TARGET_FORCE_ERR that the fixed AL_MIN_UNC 0.02 would skip"]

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


def ensemble_hash(model_dirs: list[Path], checkpoint: str, *, verify_training: bool = False) -> tuple[str, list[dict]]:
    members = []
    if len(model_dirs) < 2:
        raise ValueError("ensemble needs at least two members")
    generations = set()
    seeds = set()
    first_epoch = []
    initializers = set()
    for d in model_dirs:
        ck = Path(d) / checkpoint
        members.append({"logdir": str(Path(d).resolve()), "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest()})
        if verify_training:
            root = Path(d).parent.parent
            bootstrap = json.loads((root / "data/bootstrap.json").read_text())
            source = Path(bootstrap["source"])
            for name, field in (("train.extxyz", "source_sha256"), ("validation.extxyz", "validation_sha256")):
                if hashlib.sha256((source / name).read_bytes()).hexdigest() != bootstrap[field]:
                    raise ValueError("stale ensemble bootstrap source; rebuild the committee")
            generations.add((bootstrap["source_sha256"], bootstrap["validation_sha256"]))
            history = json.loads((Path(d) / "training-history.json").read_text())
            if history["status"] != "completed":
                raise ValueError(f"unfinished committee member: {d}")
            health = history["training_health"]
            initial = health["initial_validation_loss"]
            best = health["best_validation_loss"]
            if initial is None or best is None or not all(math.isfinite(value) for value in (initial, best)):
                raise ValueError(f"missing or nonfinite training-health evidence: {d}")
            if best >= initial:
                raise ValueError(f"committee member did not improve over its initializer: {d}")
            first_epoch.append(history["best_epoch"] == 1)
            key = history["checkpoint_key"]
            initializers.add(json.dumps(key.get("gfm_files_sha256"), sort_keys=True))
            if "gfm" in key:
                for name, expected in (key.get("gfm_files_sha256") or {}).items():
                    if hashlib.sha256((Path(key["gfm"]) / name).read_bytes()).hexdigest() != expected:
                        raise ValueError(f"changed committee initializer: {d}")
            seed = key["seed"]
            if seed in seeds:
                raise ValueError("committee training seeds must be distinct")
            seeds.add(seed)
            member_name = Path(d).name.removeprefix("model-m")
            dataset = root / "data" / f"member-{member_name}" / "train.extxyz"
            dataset_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
            if dataset_hash != key["dataset_sha256"] or key["validation_sha256"] != bootstrap["validation_sha256"]:
                raise ValueError(f"stale training inputs for committee member: {d}")
            members[-1].update(training_health=health, seed=seed, dataset_sha256=dataset_hash)
    if len({member["checkpoint_sha256"] for member in members}) != len(members):
        raise ValueError("ensemble contains duplicate checkpoint contents")
    if verify_training and (len(generations) != 1 or len(initializers) != 1 or all(first_epoch)):
        raise ValueError("mixed ensemble generations or every member selected epoch 1; retrain and qualify")
    digest = hashlib.sha256(json.dumps([m["checkpoint_sha256"] for m in members]).encode()).hexdigest()[:16]
    return digest, members


def missed(scores, errors, *, target: float, max_missed: float = MAX_MISSED) -> dict:
    """Of the labels whose real error exceeds the target, the fraction the fixed threshold would have skipped."""
    if len(scores) != len(errors) or len(scores) == 0:
        raise ValueError("scores and errors must be nonempty and equally sized")
    if not math.isfinite(target) or target <= 0 or any(
        not math.isfinite(value) or value < 0 for value in [*scores, *errors]
    ):
        raise ValueError("calibration requires finite nonnegative scores/errors and a positive target")
    bad = [s for s, e in zip(scores, errors) if e > target]
    n_missed = sum(1 for s in bad if s < FIXED_MIN_UNC)
    frac = n_missed / len(bad) if bad else 0.0
    return {"n_labels": len(scores), "n_above_target": len(bad), "n_missed": n_missed, "threshold": FIXED_MIN_UNC,
            "missed_fraction": frac, "max_missed_fraction": max_missed, "fails": frac > max_missed}


def calibrate(scores, errors, *, target: float, partition: str) -> dict:
    from matsim_agents.workflows.active_learning.uncertainty import calibrate_uncertainty  # engine at the pin

    check = missed(scores, errors, target=target)
    report = calibrate_uncertainty(scores, errors, error_threshold=target, partition=partition)
    report["fixed_threshold_check"] = check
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
        self._log(1, digest, "held-out check after retraining", report["fixed_threshold_check"])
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
        self._log(len(rec["checks"]) + 1, digest, "cycle check on new labels", check)
        return self._write(rec)

    def _log(self, cycle: int, digest: str, subject: str, check: dict) -> None:
        AgentLog(self.root.parent.parent, "uq", MONITORS).write(cycle, subject=f"ensemble {digest}: {subject}",
            observations=check, decision="fail" if check["fails"] else "pass",
            reason=f"{check['n_missed']} of {check['n_above_target']} frames with force error above the target had "
                   f"disagreement below {FIXED_MIN_UNC} ({check['missed_fraction']:.0%}; limit {MAX_MISSED:.0%})",
            rules=[{"rule": "AL_MIN_UNC fixed", "threshold": FIXED_MIN_UNC, "observed": check.get("threshold"),
                    "passed": check.get("threshold") == FIXED_MIN_UNC},
                   {"rule": "fraction of frames above the target skipped by AL_MIN_UNC",
                    "threshold": MAX_MISSED, "observed": check["missed_fraction"], "passed": not check["fails"]}],
            alternatives=["pass", "fail (the AL agent decides grow or stop)"],
            inputs=[self.path(digest)], actions=[f"recorded in {self.path(digest)}"], pillars=["P2", "P3", "P6"])

    def gate(self, digest: str, output_dir: Path, agent=None) -> tuple[int, str]:
        """Exit code for the next AL cycle: 0 run, 3 not checked yet (retry after `uq calibrate`), 5 failed (owner decides),
        6 AL stopped by the AL agent (the workflow moves on with the best qualified MLIP).

        With an AL agent, a failed check is the agent's decision: grow (run with the bigger budget) or stop.
        Without one, a failed ensemble runs one cycle only with a signed override, agents/approvals/uq-<hash>.yaml."""
        if agent is not None and agent.stopped():
            last = agent.history()[-1]
            return 6, f"AL stopped by the AL agent (cycle {last['cycle']}: {last['reason']}); continue with the best MLIP"
        if not self.path(digest).is_file():
            return 3, f"ensemble {digest} is not checked: run `uq calibrate` on held-out labels first"
        rec = self.load(digest)
        if not rec["failed"]:
            return 0, f"ensemble {digest}: fixed AL_MIN_UNC {FIXED_MIN_UNC} eV/A passes the check"
        if agent is not None and agent.history() and agent.history()[-1]["decision"] == "grow":
            b = agent.current()
            return 0, (f"ensemble {digest}: check failed; AL agent decision: collect more DFT "
                       f"(AL_N_SELECT={b['n_select']}, AL_MAX_DFT={b['max_dft']}, next-cycle.env)")
        failing = [c for c in [rec["calibration"]["fixed_threshold_check"], *rec["checks"]] if c["fails"]][-1]
        numbers = (f"{failing['n_missed']} of {failing['n_above_target']} frames with force error above "
                   f"{rec['target_force_err_eV_per_A']} eV/A had disagreement below {FIXED_MIN_UNC} "
                   f"({failing['missed_fraction']:.0%} > {MAX_MISSED:.0%})")
        used = {o["approval"] for o in rec.get("overrides", [])}
        scope = f"uq-{digest}"
        try:
            appr = approvals.load(output_dir, scope)
        except approvals.ApprovalError:
            appr = None
        if appr is not None and str(appr.path) not in used:
            rec.setdefault("overrides", []).append({
                "approval": str(appr.path), "approved_by": appr.approved_by,
                "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "accepted": numbers})
            self._write(rec)
            appr.path.rename(appr.path.with_suffix(".used.yaml"))
            return 0, f"ensemble {digest}: FAILED the check ({numbers}); one cycle allowed by {appr.approved_by}'s override"
        return 5, (f"ensemble {digest}: FAILED the check: {numbers}. Cycle refused; AL_MIN_UNC stays {FIXED_MIN_UNC}. "
                   "Options: retrain a more diverse ensemble (HPO settings across members, more bootstrap variety, "
                   "or add the missed frames to training) and run `uq calibrate`; or accept this ensemble for one "
                   f"cycle with a signed {output_dir}/agents/approvals/{scope}.yaml; or stop AL for this cell.")
