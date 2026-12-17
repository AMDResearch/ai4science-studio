"""Command line: python -m campaign_agents (run with PYTHONPATH=<studio>/tools and the engine Python, MATSIM_PY).

  status   CAMPAIGN.yaml                      stage table
  tick     CAMPAIGN.yaml [--plan-only]        advance every ready stage once
  hpo      CAMPAIGN.yaml plan|submit|collect|best|reruns  [--data DIR --init DIR] [--llm] [--dry-run]
  scf      CAMPAIGN.yaml GROUP plan|submit|collect|best   [--llm] [--dry-run]
  uq       CAMPAIGN.yaml calibrate|check|gate --models DIR... [--labels FILE] [--dft-used N]
           (checks the FIXED AL_MIN_UNC 0.02; after `check` the AL agent decides grow / continue / stop)

OUTPUT_DIR (env, or --output-dir) is the campaign run directory, as for the stage scripts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import al_agent, coordinator, graph, hpo, scf_tuning, state, uq_calibration


def _table(rows) -> None:
    width = max((len(r[0]) for r in rows), default=10)
    for sid, stage_state, note in rows:
        print(f"{sid:<{width}}  {stage_state:<22}  {note}")


def _uq_scores_errors(campaign: graph.Campaign, models: list[Path], labels: Path, evidence_path=None):
    """Ensemble disagreement and primary-model force MAE on labelled frames (engine scorer, as AL acquisition)."""
    import numpy as np
    import yaml
    from ase.io import read
    from matsim_agents.backends.mlip.calculator import build_ensemble
    from matsim_agents.workflows.active_learning.candidates import Candidate
    from matsim_agents.workflows.active_learning.uncertainty import (
        _forces_from,
        score_ensemble,
    )

    al = campaign.path.parent / "config" / "al.yaml"
    raw = yaml.safe_load(al.read_text())["mlip"]
    block = {k: v for k, v in raw.items() if k not in ("logdir", "ensemble_models", "checkpoint", "hydragnn_root")}
    block.update(logdir=str(models[0]), ensemble_models=[str(m) for m in models[1:]],
                 checkpoint=os.environ.get("AL_CHECKPOINT", "ft_model.pk"), hydragnn_root=os.environ["HYDRAGNN_DIR"])
    calcs = build_ensemble(block)
    frames = read(labels, index=":")
    cands = [Candidate(candidate_id=str(i), atoms=a, seed_path="", md_step=0) for i, a in enumerate(frames)]
    scores = score_ensemble(cands, calcs)
    errors = []
    records = []
    for atoms, candidate, score in zip(frames, cands, scores):
        reference = atoms.arrays.get("forces")
        if reference is None:
            reference = atoms.get_forces()
        error = float(np.mean(np.abs(_forces_from(calcs[0], atoms) - reference)))
        errors.append(error)
        records.append({
            "frame_id": atoms.info.get("frame_id", candidate.candidate_id),
            "symbols": atoms.get_chemical_symbols(),
            "positions_A": atoms.positions.tolist(), "cell_A": atoms.cell.array.tolist(),
            "score_eV_per_A": float(score), "primary_force_mae_eV_per_A": error,
            "ensemble": candidate.provenance["ensemble_force_statistics"],
        })
    if evidence_path is not None:
        digest, members = uq_calibration.ensemble_hash(models, os.environ.get("AL_CHECKPOINT", "ft_model.pk"))
        path = Path(evidence_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"ensemble_hash": digest, "members": members,
                                    "labels": str(labels), "structures": records}, indent=2) + "\n")
    return list(map(float, scores)), errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="campaign_agents", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["status", "performance", "tick", "hpo", "scf", "uq", "reserve", "al-select", "al-shards",
                                        "hypotheses", "hypotheses-status", "settle", "digest", "promote-model", "mark-reset", "ramp", "perf-report"])
    ap.add_argument("campaign")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR"))
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--no-llm", action="store_true", help="disable LLM proposals/review explanations for offline diagnostics")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--data"); ap.add_argument("--init"); ap.add_argument("--labels")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--dft-used", default=0, help="uq check: DFT labels this cycle bought")
    ap.add_argument("--scope")
    ap.add_argument("--node-hours", type=float)
    ap.add_argument("--job")
    ap.add_argument("--slurm-job")
    ap.add_argument("--outside-envelope", action="store_true")
    a = ap.parse_args(argv)
    if not a.output_dir:
        ap.error("set OUTPUT_DIR or --output-dir")
    out = Path(a.output_dir).resolve()
    campaign_yaml = Path(a.campaign).resolve()
    campaign = graph.load(campaign_yaml)
    cdir = campaign_yaml.parent
    # Studio's node_hour_cap is a hard stop for every reservation (approvals.studio_node_hour_cap); the campaign file's value replaces an inherited one.
    if campaign.data.get("node_hour_cap"):
        os.environ["AI4S_NODE_HOUR_CAP"] = f"{float(campaign.data['node_hour_cap']):g}"
    slot_limits = campaign.data.get("execution_policy", {}).get("max_concurrent_per_task", {})
    if a.command == "performance":
        from .performance import collect
        print(json.dumps(collect(out), indent=2, sort_keys=True))
        return 0
    if a.command == "reserve":
        if not a.scope or a.node_hours is None or a.node_hours <= 0:
            ap.error("reserve needs --scope and a positive --node-hours")
        try:
            approval = coordinator.approvals.Authority(out).reserve(
                a.scope, a.job or f"manual-{a.scope}-{os.getpid()}", a.node_hours,
                outside_envelope=a.outside_envelope)
        except coordinator.approvals.ApprovalError as exc:
            print(str(exc), file=sys.stderr)
            return 6
        print(json.dumps({"scope": a.scope, "node_hours": a.node_hours,
                          "account": approval.account, "max_node_hours": approval.max_node_hours}))
        return 0
    if a.command == "hypotheses":
        from . import hypotheses
        al = campaign.data["active_learning"]
        seed = Path(a.data) if a.data else None
        initial = hypotheses.validate(json.loads(seed.read_text()), int(al["hypotheses_per_cycle"])) if seed else None
        print(json.dumps(hypotheses.advance(
            campaign_yaml, out, campaign_data=campaign.data, count=int(al["hypotheses_per_cycle"]),
            max_concurrent=int(al["max_concurrent_hypotheses"]), use_llm=not a.no_llm, initial=initial),
            sort_keys=True, default=str))
        return 0
    if a.command == "ramp":
        from . import ramp
        step = (a.args or ["sweep"])[0]
        print(json.dumps(ramp.run(campaign.data, out, step=step, models=a.models), indent=2, sort_keys=True))
        return 0
    if a.command == "perf-report":
        from .performance import report
        print(json.dumps(report(out), indent=2, sort_keys=True, default=str))
        return 0
    if a.command == "mark-reset":
        from . import events
        events.emit(out, "campaign_reset", reason=" ".join(a.args) or "stage states reset")
        return 0
    if a.command == "digest":
        from . import events
        print(json.dumps(events.build_digest(out), indent=2, sort_keys=True, default=str))
        return 0
    if a.command == "promote-model":
        from .models import promote
        if not a.data or not a.labels:
            ap.error("promote-model needs --data CANDIDATE_ENV and --labels QUALIFICATION_RECORD")
        print(json.dumps(promote(out, Path(a.data), Path(a.labels),
                                 comparison_frames=Path(a.args[0]) if a.args else None,
                                 baseline=Path(a.init) if a.init else None), sort_keys=True, default=str))
        return 0
    if a.command == "settle":
        actual = coordinator.approvals.Authority(out).reconcile_job(a.scope, a.job, sacct_job=[a.slurm_job])
        print(json.dumps({"scope": a.scope, "job": a.job, "node_hours": actual}))
        return 0
    if a.command == "hypotheses-status":
        from . import hypotheses
        print(hypotheses.driver_status(out, int(campaign.data["active_learning"]["max_hypothesis_cycles"])))
        return 0
    if a.command == "al-shards":
        from . import al_shard
        al = campaign.data["active_learning"]
        fanout = Path(a.data or out / "active-learning-fanout")
        plan = json.loads((fanout / "fanout-plan.json").read_text())
        cycle = int((a.args or ["1"])[0])
        observations = al_shard.collect(plan, fanout) if cycle > 1 else {}
        result = al_shard.run_cycle(
            plan, observations, cycle=cycle, output_dir=out, campaign_dir=cdir, campaign_data=campaign.data,
            budget=sum(int(v) for v in al["dft_labels_per_tier"].values()),
            floor=int(al["large_tier_label_floor"]), max_concurrent=int(al["max_concurrent_llm_agents"]),
            use_llm=not a.no_llm, fanout=fanout)
        result["apply"] = al_shard.apply(plan, fanout, out, cycle)
        print(json.dumps(result, sort_keys=True))
        return 0
    if a.command == "al-select":
        choice = al_agent.ALAgent(cdir, out).select_cycle(campaign.data, use_llm=not a.no_llm)
        print(json.dumps(choice, sort_keys=True))
        return 0

    if a.command == "status":
        _table(coordinator.status(campaign_yaml, out))
    elif a.command == "tick":
        _table(coordinator.tick(campaign_yaml, out, plan_only=a.plan_only, use_llm=not a.no_llm))
    elif a.command == "hpo":
        action = (a.args or ["plan"])[0]
        agent = hpo.HPO(cdir, out, Path(a.data or out / "finetune" / "data"),
                        Path(a.init or os.environ.get("MATSIM_HYDRAGNN_LOGDIR", "")))
        if action in ("plan", "submit"):
            with state.AgentSlots(out, "hpo", int(slot_limits.get("hpo", 1))):
                batch = agent.next_batch(campaign_data=campaign.data, use_llm=not a.no_llm)
            for b in batch:
                print(json.dumps(b, sort_keys=True))
            if action == "submit":
                with state.AgentSlots(out, "hpo", int(slot_limits.get("hpo", 1))):
                    print("submitted:", agent.submit(batch, dry_run=a.dry_run))
        elif action == "reruns":
            with state.AgentSlots(out, "hpo", int(slot_limits.get("hpo", 1))):
                batch = agent.reruns()
            print("\n".join(json.dumps(b, sort_keys=True) for b in batch) or "no re-runs needed")
            if batch and not a.dry_run:
                with state.AgentSlots(out, "hpo", int(slot_limits.get("hpo", 1))):
                    print("submitted:", agent.submit(batch, dry_run=False))
        elif action == "collect":
            print(f"collected {agent.collect()} trials")
        elif action == "best":
            print(json.dumps(agent.best(), indent=2, sort_keys=True))
    elif a.command == "scf":
        if len(a.args) < 2:
            ap.error("scf needs GROUP and an action")
        group, action = a.args[:2]
        agent = scf_tuning.SCFTuning(cdir, out)
        if action in ("plan", "submit"):
            with state.AgentSlots(out, "scf_tuning", int(slot_limits.get("scf_tuning", 1))):
                batch = agent.next_batch(group, campaign_data=campaign.data, use_llm=not a.no_llm)
            for b in batch:
                print(json.dumps(b, sort_keys=True))
            if action == "submit":
                with state.AgentSlots(out, "scf_tuning", int(slot_limits.get("scf_tuning", 1))):
                    print("submitted:", agent.submit(group, batch, dry_run=a.dry_run,
                                                     engine_root=Path(os.environ["MATSIM_AGENTS_REPO"])))
        elif action == "collect":
            print(f"collected {agent.collect(group)} trials")
        elif action == "best":
            print(json.dumps(agent.best(group), indent=2, sort_keys=True))
    elif a.command == "uq":
        action = (a.args or ["gate"])[0]
        if not a.models or len(a.models) < 2:
            ap.error("uq needs --models (primary first, at least 2)")
        models = [Path(m) for m in a.models]
        store = uq_calibration.Store(out)
        digest, members = uq_calibration.ensemble_hash(
            models, os.environ.get("AL_CHECKPOINT", "ft_model.pk"), verify_training=True
        )
        target = uq_calibration.target_from(cdir / "config" / "al.yaml")
        if action == "gate":
            rc, msg = store.gate(digest, out, agent=al_agent.ALAgent(cdir, out))
            print(msg)
            return rc
        if not a.labels:
            ap.error(f"uq {action} needs --labels (held-out labelled extxyz)")
        evidence = store.root / f"{digest}-{action}-{time.time_ns()}.json"
        scores, errors = _uq_scores_errors(campaign, models, Path(a.labels), evidence)
        if action == "calibrate":
            rec = store.save(digest, members, target, uq_calibration.calibrate(scores, errors, target=target,
                                                                                partition="validation"))
            print(json.dumps({k: rec[k] for k in ("ensemble_hash", "target_force_err_eV_per_A", "min_unc_eV_per_A", "failed")}))
            return 3 if rec["failed"] else 0
        elif action == "check":
            rec = store.add_check(digest, uq_calibration.missed(scores, errors, target=target))
            check = rec["checks"][-1]
            with state.AgentSlots(out, "active_learning", int(slot_limits.get("active_learning", 1))):
                row = al_agent.ALAgent(cdir, out).decide(
                    check, dft_used=int(a.dft_used), ensemble=digest)
            print(json.dumps({"check": check, "decision": row}, sort_keys=True))
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
