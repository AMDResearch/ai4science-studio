"""HPO agent: fine-tuning hyperparameters of the campaign model (magnetic-2 variant only).

Each trial is one magnetic-2 fine-tune on the finetune training set, 8 trials per Lux node through the engine job
(deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh, engine #173: one variant t<id> per trial, settings from its own
FT_VARIANT_ENV_DIR/t<id>.env, FT_SKIP_EVAL=1). The control (magnetic 0) is not searched; it is trained once with the winning settings.

Score: the mean, over energy, forces, stress and moments, of each term's validation RMSE at the best epoch divided
by the same term at epoch 1 (the trainer's held-out partition, never the stage-12 crystals). The weighted total
loss is not compared across trials: a trial's loss weights change its scale (lesson of 2026-12-08).
A trial is a result only if it trained: its best epoch is past the first EARLY_BEST of the run (else diverged), no
other variant held its node (else serialized), and its final validation loss is within LAST_OVER_BEST of its best
(else unstable). Every batch carries the baseline: on 2026-12-08 the baseline settings converged on one node and
diverged on another, so a trial is compared with a baseline run in the same job, not an older one.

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

from . import approvals, lessons, search
from .agent_log import AgentLog

MONITORS = ["trial status (trials.jsonl)", "best validation loss per trial (trainer log)",
            "seed-to-seed spread of the top configurations", "approved node-hours and the ledger"]

SCOPE = "finetune_hpo"
NODE_HOURS_PER_JOB = 4.0  # one Lux node, the 4 h wall time of the training job
TRIALS_PER_JOB = 8
BEST_EPOCH = re.compile(r"Best epoch (\d+)/(\d+): val=([0-9.eE+-]+)")
EPOCH_VAL = re.compile(r"Epoch (\d+)/\d+: train=[0-9.eE+-]+ val=([0-9.eE+-]+)")
VAL_TERMS = re.compile(r"Epoch (\d+)/\d+ terms: val (.*)")
TERM_RMSE = re.compile(r"(energy|forces|stress|moments)=[0-9.eE+-]+ \(rmse ([0-9.eE+-]+) ")
SERIALIZED = "step creation temporarily disabled"
DIVERGED = "the fine-tune diverged"  # engine #180: no finite val loss, nothing saved
SPIKE_RATIO = 2.0  # an epoch whose validation loss is more than twice the previous one
LAST_OVER_BEST = 1.2  # 2026-12-08 sweep: settled runs end at 1.00x their best, failed ones at 1.3-1.9x
EARLY_BEST = 0.1  # a best epoch in the first 10 % of the run, then no recovery: diverged
ENV_OF = {
    "lr": "FT_LR", "epochs": "FT_EPOCHS", "batch_size": "FT_BATCH", "stress_weight": "FT_STRESS_WEIGHT",
    "moment_weight": "FT_MOMENT_WEIGHT", "energy_weight": "FT_ENERGY_WEIGHT", "force_weight": "FT_FORCE_WEIGHT",
    "warmup_frac": "FT_WARMUP_FRAC",
}


class HPO:
    def __init__(self, campaign_dir: Path, output_dir: Path, data_dir: Path, init: Path, engine_root: Path | None = None):
        self.campaign_dir = Path(campaign_dir)
        self.space_path = self.campaign_dir / "config" / "finetune-hpo-lux.yaml"
        self.space = search.load_space(self.space_path)
        for name in self.space.knobs:
            if name not in ENV_OF:
                raise ValueError(f"finetune-hpo-lux.yaml: {name} has no trainer setting")
        self.root = output_dir / "finetune-hpo"
        self.trials = search.Trials(self.root / "trials.jsonl")
        self.output_dir, self.data_dir, self.init = output_dir, data_dir, init
        self.engine_root = Path(engine_root or os.environ.get("MATSIM_AGENTS_REPO", "."))
        self.job = self.engine_root / "deployments" / "lux" / "jobs" / "job-hydragnn-formation-ft-lux.sh"

    def next_batch(self, *, campaign_data: dict | None, use_llm: bool, seed: int = 0) -> list[dict]:
        batch = self._with_baseline(self._next_batch(campaign_data=campaign_data, use_llm=use_llm, seed=seed))
        done = [r for r in self.trials.all() if r.get("status") == "done"]
        best = min(done, key=score, default=None)
        AgentLog(self.output_dir, "hpo", MONITORS, campaign_dir=self.campaign_dir).write(
            self._cycle(), subject="next batch", observations={
                "trials_done": len(done), "trials_failed": sum(r.get("status") == "failed" for r in self.trials.all()),
                "trials_rejected": {s: sum(r.get("status") == s for r in self.trials.all()) for s in REJECTED},
                "trials_running": sum(r.get("status") == "submitted" for r in self.trials.all()),
                "best_so_far": best and {"config": best["config"], "score": score(best)},
                "proposed": batch}, decision=f"propose {len(batch)} trials",
            reason="; ".join(sorted({b['reason'] for b in batch})) or "no new configuration left in the space",
            rules=[{"rule": "every proposed config inside the declared search space", "threshold": "finetune-hpo-lux.yaml",
                    "observed": f"{len(batch)} validated", "passed": True}],
            alternatives=["baseline + space-filling (first batch)", "LLM proposal", "space-filling fallback"],
            inputs=[self.trials.path, self.space_path], actions=[f"{len(batch)} trials proposed (not submitted)"],
            pillars=["P2", "P4"])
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
            good = self._agent_proposals(campaign_data, n)
            if good:
                return good
        fresh = [c for c in self.space.space_filling(4 * n, seed + len(done)) if not self.trials.seen(c)]
        return [{"config": c, "reason": "space-filling (no LLM proposal)"} for c in fresh[:n]]

    def _agent_proposals(self, campaign_data: dict, n: int) -> list[dict]:
        """Each HPO agent makes its own LLM call; agents see each other's picks and never duplicate them."""
        count = int((campaign_data.get("active_learning") or {}).get("hpo_agents", 1))
        knobs = list(self.space.knobs)
        picks: list[dict] = []
        per_agent = max(1, -(-n // count))
        for i in range(count):
            agent = {"agent_id": f"hpo-{i:02d}", "of": count,
                     "focus": f"lead with knob {knobs[i % len(knobs)]!r}; vary others only to test it"}
            try:
                got = search.llm_batch(self.space, self.trials, campaign_data=campaign_data, role="hpo",
                                       objective=OBJECTIVE, n=per_agent, agent=agent,
                                       exclude=[p["config"] for p in picks],
                                       earlier=lessons.earlier_trials(self.output_dir, "finetune-hpo/trials.jsonl"))
            except Exception as exc:  # noqa: BLE001 - one agent failing must not stop the others
                print(f"HPO agent {agent['agent_id']}: LLM proposal failed ({type(exc).__name__}: {exc})")
                continue
            picks += [p for p in got if "config" in p]
        return picks[:n]

    def _with_baseline(self, batch: list[dict]) -> list[dict]:
        """Put a baseline run (seed = next job index) first in the batch unless it already has one."""
        base = self.space.default()
        if any(b.get("config") == base for b in batch):
            return batch
        seed = self._cycle()
        return [{"config": base, "seed": seed, "reason": "baseline in the same job"}] + batch[:TRIALS_PER_JOB - 1]

    def submit(self, batch: list[dict], *, dry_run: bool) -> list[str]:
        auth = approvals.Authority(self.output_dir)
        appr = auth.resolve(SCOPE)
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
            # Max's 1 s rocm-smi wrapper is opt-in (AI4S_GPU_WRAPPER=1); Studio's Omnistat policy is the default.
            wrapper = [str(self.campaign_dir / "stages" / "gpu_telemetry_job.sh")] if os.environ.get("AI4S_GPU_WRAPPER") == "1" else []
            cmd = ["sbatch", "--parsable", "-A", appr.account, "-p", os.environ.get("PARTITION", "batch"), "-N", "1", "-t", "04:00:00",
                   f"--gpus-per-node={os.environ.get('GPUS_PER_NODE', '8')}", "-J", f"{os.environ.get('SLURM_JOB_PREFIX', 'walloy')}-hpo-{first}",
                   "-o", str(self.root / "%x-%j.out"), "-e", str(self.root / "%x-%j.err"),
                   "--export", ",".join([
                       "ALL", f"PROJECT_ROOT={self.engine_root}", f"FT_DATA={self.data_dir}", f"FT_INIT={self.init}",
                       f"FT_OUT={self.root / 'models'}", f"FT_VARIANT_ENV_DIR={envs}", "FT_SKIP_EVAL=1",
                       f"FT_VARIANTS={variants}", "FT_MAGNETIC_ELEMENTS=Cr", "FT_READOUT=node_sum",
                       f"MATSIM_MAX_NODE_HOURS={NODE_HOURS_PER_JOB:g}",
                       f"PERF_DIR={self.output_dir / 'agents' / 'performance' / 'gpu' / 'hpo'}",
                   ]), *wrapper, str(self.job)]
            if dry_run:
                print("would run:", " ".join(shlex.quote(c) for c in cmd))
                continue
            if os.environ.get("BUDGET_RESERVED") != "1":
                auth.reserve(SCOPE, f"hpo-{first}", NODE_HOURS_PER_JOB)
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
            if BEST_EPOCH.search(text):
                status, metrics = assess(text)
                self.trials.add({"trial": row["trial"], "status": status, "metrics": metrics})
                lessons.record(self.output_dir, "hpo", "trial", outcome=status, config=row.get("config"),
                               seed=row.get("seed"), **{k: metrics.get(k) for k in
                                                        ("score", "best_val_loss", "best_epoch", "epochs", "spikes")})
                n += 1
            elif DIVERGED in text:
                self.trials.add({"trial": row["trial"], "status": "diverged", "metrics": {"error": text[-400:]}})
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
            vals = [score(r) for r in rows]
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
        lessons.record(self.output_dir, "hpo", "winner", outcome="confirmed" if confirmed else "unconfirmed",
                       config=winner["config"], score=winner["mean_val_loss"], n_seeds=winner["n_seeds"],
                       baseline_score=baseline and baseline["mean_val_loss"])
        record = {"winner": winner, "baseline": baseline, "confirmed": confirmed, "ranking": scored[:5],
                  "note": "mean_val_loss is the score (per-term validation RMSE over epoch 1, averaged); "
                          "stage 12 is still the gate. "
                          "Confirmed needs 3 seeds and a margin over the baseline larger than the seed spread."}
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "best.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        margin = (baseline["mean_val_loss"] - winner["mean_val_loss"]) if baseline else None
        AgentLog(self.output_dir, "hpo", MONITORS, campaign_dir=self.campaign_dir).write(
            max(1, self._cycle() - 1), subject="winner", observations={
                "ranking_top5": scored[:5], "baseline": baseline, "winner": winner},
            decision="adopt the winner (best.env written)" if confirmed else "keep the current settings",
            reason=("3 seeds and a margin over the baseline larger than the seed spread" if confirmed else
                    f"winner has {winner['n_seeds']} seed(s); needs 3 and a margin over the baseline larger than "
                    "the seed spread"),
            rules=[{"rule": "winner has at least 3 seeds", "threshold": 3, "observed": winner["n_seeds"],
                    "passed": winner["n_seeds"] >= 3},
                   {"rule": "margin over the baseline larger than the seed spread",
                    "threshold": winner["half_range"], "observed": margin,
                    "passed": baseline is None or winner is baseline or (margin or 0) > (winner["half_range"] or 0)}],
            alternatives=["adopt the winner", "keep the current settings", "re-run the top configs with more seeds"],
            inputs=[self.trials.path], actions=[f"wrote {self.root / 'best.json'}"]
            + ([f"wrote {self.root / 'best.env'}"] if confirmed else []), pillars=["P1", "P4", "S5"])
        best_env = self.root / "best.env"
        if confirmed:
            winning_trial = min((r for r in done if r["config"] == winner["config"]), key=score)
            winning_model = self.root / "models" / f"model-t{winning_trial['trial']}"
            best_env.write_text(
                "# Written by the HPO agent: confirmed fine-tune model and settings.\n"
                f"export MATSIM_HYDRAGNN_LOGDIR={shlex.quote(str(winning_model))}\n"
                "export MATSIM_HYDRAGNN_CHECKPOINT=ft_model.pk\n"
                + "".join(f"export {ENV_OF[k]}={shlex.quote(str(v))}\n" for k, v in winner["config"].items())
            )
        else:
            best_env.unlink(missing_ok=True)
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


OBJECTIVE = ("minimise the score of the magnetic-2 fine-tune: the mean over energy, forces, stress and moments of each "
             "term's validation RMSE at the best epoch over its epoch-1 value. Trials marked diverged, unstable or "
             "serialized are not results: avoid the settings that diverged, and do not re-propose a serialized trial")
REJECTED = ("diverged", "unstable", "serialized")


def assess(text: str) -> tuple[str, dict]:
    """Status and numeric metrics of a finished trainer log (see the module docstring)."""
    epoch, total, best_val = BEST_EPOCH.findall(text)[-1]
    vals = [float(v) for _, v in EPOCH_VAL.findall(text)]
    terms = {int(e): dict((k, float(r)) for k, r in TERM_RMSE.findall(body)) for e, body in VAL_TERMS.findall(text)}
    metrics = {"best_val_loss": float(best_val), "best_epoch": int(epoch), "epochs": int(total),
               "spikes": sum(b > SPIKE_RATIO * a for a, b in zip(vals, vals[1:]) if a > 0),
               "last_over_best": vals[-1] / float(best_val) if vals and float(best_val) > 0 else None}
    first, at_best = terms.get(1, {}), terms.get(int(epoch), {})
    for k, v in at_best.items():
        metrics[f"val_rmse_{k}"] = v
    ratios = [at_best[k] / first[k] for k in at_best if first.get(k)]
    if ratios:
        metrics["score"] = sum(ratios) / len(ratios)
    if SERIALIZED in text:
        return "serialized", metrics
    if int(epoch) <= max(1, EARLY_BEST * int(total)):
        return "diverged", metrics
    if metrics["last_over_best"] is not None and metrics["last_over_best"] > LAST_OVER_BEST:
        return "unstable", metrics
    return "done", metrics


def score(row: dict) -> float:
    """Lower is better; trials logged before per-term lines fall back to the weighted loss."""
    m = row["metrics"]
    return m.get("score", m["best_val_loss"])
