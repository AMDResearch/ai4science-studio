"""HPO agent: fine-tuning hyperparameters of the campaign model (magnetic-2 variant only).

Each trial is one magnetic-2 fine-tune on the finetune training set, 8 trials per Lux node through the engine job
(deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh, engine #173: one variant t<id> per trial, settings from its own
FT_VARIANT_ENV_DIR/t<id>.env, FT_SKIP_EVAL=1). The score is the trainer's best
validation loss on its own held-out partition (never the qualification crystals of stage 12). The control (magnetic 0)
is not searched; it is trained once with the winning settings (minus the moment weight).

  plan      : print the next batch (no submission)
  submit    : write and submit the next batch (needs OUTPUT_DIR/agents/approvals/finetune_hpo.yaml)
  collect   : read finished trials' logs into trials.jsonl
  best      : write best.json and handoff.env (re-runs of the top 2 with 2 more seeds must agree)
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from pathlib import Path

from . import approvals, search
from .agent_log import AgentLog

MONITORS = ["trial status (trials.jsonl)", "best validation loss per trial (trainer log)",
            "seed-to-seed spread of the top configurations", "approved node-hours and the ledger"]

SCOPE = "finetune_hpo"
NODE_HOURS_PER_JOB = 4.0  # one Lux node, the 4 h wall time of the training job
TRIALS_PER_JOB = 8
BEST_EPOCH = re.compile(r"Best epoch (\d+)/(\d+): val=([0-9.eE+-]+)")
ENV_OF = {
    "lr": "FT_LR", "epochs": "FT_EPOCHS", "batch_size": "FT_BATCH", "stress_weight": "FT_STRESS_WEIGHT",
    "moment_weight": "FT_MOMENT_WEIGHT", "energy_weight": "FT_ENERGY_WEIGHT", "force_weight": "FT_FORCE_WEIGHT",
    "warmup_frac": "FT_WARMUP_FRAC",
}


class HPO:
    def __init__(self, campaign_dir: Path, output_dir: Path, data_dir: Path, init: Path, engine_root: Path | None = None):
        self.space = search.load_space(campaign_dir / "config" / "finetune-hpo-lux.yaml")
        for name in self.space.knobs:
            if name not in ENV_OF:
                raise ValueError(f"finetune-hpo-lux.yaml: {name} has no trainer setting")
        self.root = output_dir / "finetune-hpo"
        self.trials = search.Trials(self.root / "trials.jsonl")
        self.output_dir, self.data_dir, self.init = output_dir, data_dir, init
        self.engine_root = Path(engine_root or os.environ.get("MATSIM_AGENTS_REPO", "."))
        self.job = self.engine_root / "deployments" / "lux" / "jobs" / "job-hydragnn-formation-ft-lux.sh"

    def next_batch(self, *, campaign_data: dict | None, use_llm: bool, seed: int = 0) -> list[dict]:
        batch = self._next_batch(campaign_data=campaign_data, use_llm=use_llm, seed=seed)
        done = [r for r in self.trials.all() if r.get("status") == "done"]
        best = min(done, key=lambda r: r["metrics"]["best_val_loss"], default=None)
        AgentLog(self.output_dir, "hpo", MONITORS).write(self._cycle(), subject="next batch", observations={
            "trials_done": len(done), "trials_failed": sum(r.get("status") == "failed" for r in self.trials.all()),
            "trials_running": sum(r.get("status") == "submitted" for r in self.trials.all()),
            "best_so_far": best and {"config": best["config"], "best_val_loss": best["metrics"]["best_val_loss"]},
            "proposed": batch}, decision=f"propose {len(batch)} trials",
            reason="; ".join(sorted({b['reason'] for b in batch})) or "no new configuration left in the space")
        return batch

    def _cycle(self) -> int:
        return 1 + len({r.get("job") for r in self.trials.all() if r.get("job")})

    def _next_batch(self, *, campaign_data: dict | None, use_llm: bool, seed: int = 0) -> list[dict]:
        done = self.trials.all()
        n = TRIALS_PER_JOB
        if not done:
            # Batch 1: the current settings plus a space-filling design.
            batch = [{"config": self.space.default(), "reason": "current campaign settings (baseline)"}]
            batch += [{"config": c, "reason": "space-filling start"} for c in self.space.space_filling(n - 1, seed)]
            return [b for b in batch if not self.trials.seen(b["config"])][:n]
        if use_llm and campaign_data is not None:
            try:
                proposals = search.llm_batch(self.space, self.trials, campaign_data=campaign_data, role="hpo",
                                             objective="minimise the best validation loss of the magnetic-2 fine-tune",
                                             n=n)
                good = [p for p in proposals if "config" in p]
                if good:
                    return good
            except Exception as exc:  # noqa: BLE001 - fall back to the seeded design, and say so
                print(f"HPO: LLM proposal failed ({type(exc).__name__}: {exc}); using a space-filling batch")
        fresh = [c for c in self.space.space_filling(4 * n, seed + len(done)) if not self.trials.seen(c)]
        return [{"config": c, "reason": "space-filling (no LLM proposal)"} for c in fresh[:n]]

    def submit(self, batch: list[dict], *, dry_run: bool) -> list[str]:
        appr = approvals.load(self.output_dir, SCOPE)
        ledger = approvals.Ledger(self.output_dir)
        jobs = []
        for start in range(0, len(batch), TRIALS_PER_JOB):
            chunk = batch[start:start + TRIALS_PER_JOB]
            first = self.trials.next_id()
            ids = list(range(first, first + len(chunk)))
            # One engine job trains several configs: variant t<id> per trial, its settings in envs/t<id>.env.
            envs = self.root / "variant-env"
            envs.mkdir(parents=True, exist_ok=True)
            for tid, item in zip(ids, chunk):
                (envs / f"t{tid}.env").write_text(
                    f"export FT_DATA={shlex.quote(str(self.data_dir))}\nexport FT_SEED={int(item.get('seed', 0))}\n"
                    + "".join(f"export {ENV_OF[k]}={shlex.quote(str(v))}\n" for k, v in item["config"].items())
                )
            variants = " ".join(f"t{tid}:{item['config'].get('stress_weight', 1.0)}:2" for tid, item in zip(ids, chunk))
            cmd = ["sbatch", "--parsable", "-A", appr.account, "-J", f"walloy-hpo-{first}",
                   "-o", str(self.root / "%x-%j.out"), "-e", str(self.root / "%x-%j.err"),
                   "--export", ",".join([
                       "ALL", f"PROJECT_ROOT={self.engine_root}", f"FT_DATA={self.data_dir}", f"FT_INIT={self.init}",
                       f"FT_OUT={self.root / 'models'}", f"FT_VARIANT_ENV_DIR={envs}", "FT_SKIP_EVAL=1",
                       f"FT_VARIANTS={variants}", "FT_MAGNETIC_ELEMENTS=Cr", "FT_READOUT=node_sum",
                       f"MATSIM_MAX_NODE_HOURS={appr.max_node_hours:g}",
                   ]), str(self.job)]
            if dry_run:
                print("would run:", " ".join(shlex.quote(c) for c in cmd))
                continue
            ledger.reserve(appr, f"hpo-{first}", NODE_HOURS_PER_JOB)
            job_id = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip().split(";")[0]
            for tid, item in zip(ids, chunk):
                self.trials.add({"trial": tid, "config": item["config"], "seed": int(item.get("seed", 0)),
                                 "reason": item["reason"], "status": "submitted", "job": job_id})
            jobs.append(job_id)
        return jobs

    def collect(self) -> int:
        n = 0
        for row in self.trials.all():
            if row.get("status") != "submitted":
                continue
            log = self.root / "models" / f"train-t{row['trial']}.log"
            if not log.is_file():
                continue
            text = log.read_text(errors="replace")
            match = BEST_EPOCH.findall(text)
            if match:
                epoch, total, val = match[-1]
                self.trials.add({"trial": row["trial"], "status": "done",
                                 "metrics": {"best_val_loss": float(val), "best_epoch": int(epoch), "epochs": int(total)}})
                n += 1
            elif "Traceback" in text:
                self.trials.add({"trial": row["trial"], "status": "failed", "metrics": {"error": text[-400:]}})
                n += 1
        return n

    def best(self) -> dict | None:
        """The winner must beat the baseline by more than the seed-to-seed spread of its own re-runs."""
        done = [r for r in self.trials.all() if r.get("status") == "done"]
        if not done:
            return None
        by_config: dict[str, list[dict]] = {}
        for r in done:
            by_config.setdefault(json.dumps(r["config"], sort_keys=True), []).append(r)
        scored = []
        for key, rows in by_config.items():
            vals = [r["metrics"]["best_val_loss"] for r in rows]
            mean = sum(vals) / len(vals)
            spread = (max(vals) - min(vals)) / 2 if len(vals) > 1 else None
            scored.append({"config": json.loads(key), "mean_val_loss": mean, "n_seeds": len(vals), "half_range": spread})
        scored.sort(key=lambda s: s["mean_val_loss"])
        winner = scored[0]
        baseline = next((s for s in scored if s["config"] == self.space.default()), None)
        confirmed = winner["n_seeds"] >= 3 and (
            baseline is None or winner is baseline
            or baseline["mean_val_loss"] - winner["mean_val_loss"] > (winner["half_range"] or 0)
        )
        record = {"winner": winner, "baseline": baseline, "confirmed": confirmed, "ranking": scored[:5],
                  "note": "validation loss on the trainer's held-out partition; stage 12 is still the gate. "
                          "Confirmed needs 3 seeds and a margin over the baseline larger than the seed spread."}
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "best.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        AgentLog(self.output_dir, "hpo", MONITORS).write(max(1, self._cycle() - 1), subject="winner", observations={
            "ranking_top5": scored[:5], "baseline": baseline, "winner": winner},
            decision="adopt the winner (best.env written)" if confirmed else "keep the current settings",
            reason=("3 seeds and a margin over the baseline larger than the seed spread" if confirmed else
                    f"winner has {winner['n_seeds']} seed(s); needs 3 and a margin over the baseline larger than "
                    "the seed spread"))
        if confirmed:
            (self.root / "best.env").write_text(
                "# Written by the HPO agent: confirmed fine-tune settings. Source before stages/finetune.sh.\n"
                + "".join(f"export {ENV_OF[k]}={shlex.quote(str(v))}\n" for k, v in winner["config"].items())
            )
        return record

    def reruns(self) -> list[dict]:
        """Seeds 1 and 2 for the two best configs that do not have them yet."""
        record = self.best()
        if not record:
            return []
        out = []
        for s in record["ranking"][:2]:
            have = {r.get("seed", 0) for r in self.trials.all()
                    if r.get("config") == s["config"] and r.get("status") in ("done", "submitted")}
            out += [{"config": s["config"], "seed": seed, "reason": f"seed re-run {seed} of a top-2 config"}
                    for seed in (1, 2) if seed not in have]
        return out
