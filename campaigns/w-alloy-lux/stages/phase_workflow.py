#!/usr/bin/env python3
"""Run or submit a bounded, content-addressed phase-evidence workflow under campaign approvals."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

SCRIPTS = {"prepare_phase_study.py", "phonon_convergence.py", "anharmonic_integration.py",
           "absolute_reference.py", "continuous_spin.py", "electronic_free_energy.py", "phase_free_energy.py",
           "thermal_shape.py", "spin_lattice.py", "ase_md.py"}


def digest(path):
    if not path.is_file():
        raise ValueError(f"required artifact is not a file: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(plan):
    tasks = plan["tasks"]
    if not plan.get("model_identity"):
        raise ValueError("workflow requires explicit model identity")
    if not plan.get("model_files"):
        raise ValueError("workflow requires pinned model artifact files")
    seen, ordered, produced = set(), [], set()
    for task in tasks:
        name = task["id"]
        if not name or Path(name).name != name or name in (".", "..") or name in seen:
            raise ValueError("workflow task ids must be unique single directory names")
        if task["script"] not in SCRIPTS:
            raise ValueError("workflow script is not an allowed phase-study implementation")
        if not set(task.get("dependencies", [])) <= seen:
            raise ValueError("workflow tasks must be declared in dependency order")
        if not task.get("inputs") or not task.get("outputs"):
            raise ValueError("every task requires explicit input and output files")
        outputs = {str(Path(name)) for name in task["outputs"]}
        inputs = {str(Path(name)) for name in task["inputs"]}
        if len(outputs) != len(task["outputs"]) or outputs & (inputs | produced):
            raise ValueError("task outputs must be unique, single-owner artifacts distinct from task inputs")
        produced.update(outputs)
        if not isinstance(task["arguments"], list) or not all(isinstance(value, str) for value in task["arguments"]):
            raise ValueError("task arguments must be a string list")
        if not isinstance(task["timeout_seconds"], int) or task["timeout_seconds"] < 1:
            raise ValueError("task timeout must be a positive integer")
        seen.add(name)
        ordered.append(task)
    if not tasks:
        raise ValueError("empty workflow")
    if not plan.get("completion_artifact") or plan["completion_artifact"] not in tasks[-1]["outputs"]:
        raise ValueError("last task must produce the declared completion artifact")
    resources = plan["resources"]
    if resources["nodes"] != 1:
        raise ValueError("phase workflow currently supports one-node jobs only")
    fields = resources["walltime"].split(":")
    if len(fields) != 3 or any(not value.isdigit() for value in fields):
        raise ValueError("workflow walltime must be HH:MM:SS")
    hours, minutes, seconds = map(int, fields)
    wall_seconds = hours * 3600 + minutes * 60 + seconds
    if wall_seconds <= 0 or minutes >= 60 or seconds >= 60 or wall_seconds > 24 * 3600:
        raise ValueError("invalid or excessive workflow walltime")
    if sum(task["timeout_seconds"] for task in tasks) > wall_seconds - 60:
        raise ValueError("task timeouts must fit in the allocation with a shutdown margin")
    if resources["node_hours"] < wall_seconds / 3600:
        raise ValueError("workflow budget must cover its complete allocation")
    if not isinstance(resources["gpus"], int) or not 0 <= resources["gpus"] <= 8:
        raise ValueError("workflow GPU count must be between zero and eight")
    return ordered


def context(plan, root):
    scripts = Path(__file__).resolve().parent
    implementation = {name: digest(scripts / name) for name in sorted(SCRIPTS)}
    models = {name: digest((root / name).resolve()) for name in plan["model_files"]}
    if models != plan["model_files"]:
        raise ValueError("workflow model files changed since the plan was pinned")
    return scripts, implementation


def task_signature(task, plan, root, implementation, state):
    inputs = {str((root / name).resolve()): digest((root / name).resolve()) for name in task["inputs"]}
    dependencies = {name: state[name]["signature"] for name in task.get("dependencies", [])}
    return hashlib.sha256(json.dumps({"task": task, "inputs": inputs,
        "implementation": implementation, "dependencies": dependencies,
        "model_identity": plan["model_identity"]}, sort_keys=True).encode()).hexdigest()


def task_complete(previous, signature, outputs):
    return (previous.get("signature") == signature and previous.get("status") == "complete"
            and all(path.is_file() and previous.get("outputs", {}).get(str(path)) == digest(path) for path in outputs))


def workflow_complete(plan, root, out):
    tasks = validate(plan)
    _, implementation = context(plan, root)
    ledger = out / "workflow-state.json"
    if not ledger.is_file():
        return False
    state = json.loads(ledger.read_text())
    try:
        for task in tasks:
            signature = task_signature(task, plan, root, implementation, state)
            outputs = [(root / name).resolve() for name in task["outputs"]]
            if not task_complete(state.get(task["id"], {}), signature, outputs):
                return False
    except (KeyError, ValueError, OSError):
        return False
    return True


def execute(plan, root, out):
    tasks = validate(plan)
    out.mkdir(parents=True, exist_ok=True)
    scripts, implementation = context(plan, root)
    for task in tasks:
        outputs = {(root / name).resolve() for name in task["outputs"]}
        inputs = {(root / name).resolve() for name in task["inputs"]} | {
            (root / name).resolve() for name in plan["model_files"]}
        if outputs & inputs:
            raise ValueError("resolved task outputs overlap inputs or pinned model files")
    ledger = out / "workflow-state.json"
    lock = (out / ".workflow.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = json.loads(ledger.read_text()) if ledger.is_file() else {}
    try:
        for task in tasks:
            script = scripts / task["script"]
            signature = task_signature(task, plan, root, implementation, state)
            outputs = [(root / name).resolve() for name in task["outputs"]]
            previous = state.get(task["id"], {})
            if task_complete(previous, signature, outputs):
                continue
            for path in outputs:
                if path.exists():
                    path.rename(path.with_name(f"{path.name}.superseded-{time.time_ns()}"))
            command = [sys.executable, str(script), *task["arguments"]]
            started = time.time()
            log = out / f"{task['id']}.log"
            with log.open("w") as stream:
                try:
                    result = subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT,
                                            timeout=task["timeout_seconds"], check=False)
                    returncode = result.returncode
                except subprocess.TimeoutExpired:
                    returncode = 124
            artifacts = {str(path): digest(path) for path in outputs if path.is_file()}
            complete = returncode == 0 and len(artifacts) == len(outputs)
            state[task["id"]] = {"signature": signature, "status": "complete" if complete else "failed",
                "exit_code": returncode, "seconds": time.time() - started, "outputs": artifacts, "log": str(log)}
            temporary = ledger.with_suffix(".tmp")
            temporary.write_text(json.dumps(state, indent=2) + "\n")
            temporary.replace(ledger)
            if not complete:
                raise ValueError(f"workflow task {task['id']} failed; see {log}")
    finally:
        lock.close()
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--settle", action="store_true")
    parser.add_argument("--campaign-output", type=Path)
    args = parser.parse_args()
    if sum((args.execute, args.submit, args.settle)) > 1:
        parser.error("choose --execute, --submit or --settle")
    args.plan = args.plan.resolve()
    plan = json.loads(args.plan.read_text())
    validate(plan)
    plan_sha256 = digest(args.plan)
    if args.execute:
        if not os.environ.get("SLURM_JOB_ID"):
            parser.error("phase calculations require an allocated Slurm job")
        execute(plan, args.plan.parent, args.out.resolve())
    elif args.submit or args.settle:
        if args.campaign_output is None:
            parser.error("submission requires --campaign-output for approval accounting")
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
        from campaign_agents.approvals import Authority
        authority = Authority(args.campaign_output.resolve())
        if args.settle:
            submission = json.loads((args.out / "submission.json").read_text())
            actual = authority.reconcile_job("phase_study", submission["reservation"],
                                              sacct_job=submission["job_id"].split(";", 1)[0])
            submission.update(reconcile_required=False, actual_node_hours=actual)
            (args.out / "submission.json").write_text(json.dumps(submission, indent=2) + "\n")
            return 0
        submission_path = args.out / "submission.json"
        if submission_path.is_file():
            previous = json.loads(submission_path.read_text())
            if previous.get("plan_sha256") != plan_sha256:
                raise ValueError("workflow plan changed; use a new workflow output directory")
            completed = args.plan.parent / plan["completion_artifact"]
            if completed.is_file() and workflow_complete(plan, args.plan.parent, args.out):
                print(f"workflow complete: {completed}")
                return 0
            status = subprocess.run(["sacct", "-X", "-n", "-P", "-j", previous["job_id"].split(";", 1)[0],
                                     "--format=State"], capture_output=True, text=True, check=True)
            states = [line.split("|", 1)[0].split("+", 1)[0].strip() for line in status.stdout.splitlines() if line.strip()]
            if not states or any(value in ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "SUSPENDED") for value in states):
                print(f"submitted job {previous['job_id']}")
                return 0
            raise ValueError("previous phase job ended without complete outputs; inspect logs and settle its reservation before retrying in a new output directory")
        reservation = f"phase-study-{time.time_ns()}"
        approval = authority.reserve("phase_study", reservation, plan["resources"]["node_hours"])
        command = [sys.executable, str(Path(__file__).resolve()), "--plan", str(args.plan),
                   "--out", str(args.out.resolve()), "--execute"]
        args.out.mkdir(parents=True, exist_ok=True)
        scheduler = ["sbatch", "--parsable", "-A", approval.account, "-p", plan["resources"]["partition"],
                     "-N", "1", "--exclusive", "-t", plan["resources"]["walltime"],
                     "-J", "walloy-phase-study", "-o", str(args.out.resolve() / "slurm-%j.out")]
        if plan["resources"]["gpus"]:
            scheduler.append(f"--gpus-per-node={plan['resources']['gpus']}")
        try:
            result = subprocess.run([*scheduler, "--wrap", shlex.join(command)], capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            authority.ledger.release(reservation, "phase workflow submission failed")
            raise
        (args.out / "submission.json").write_text(json.dumps({"job_id": result.stdout.strip(),
            "reservation": reservation, "scope": "phase_study", "resources": plan["resources"],
            "plan_sha256": plan_sha256, "reconcile_required": True}, indent=2) + "\n")
        print(f"submitted job {result.stdout.strip()}")
    else:
        print(json.dumps({"validated": True, "tasks": len(plan["tasks"]), "resources": plan["resources"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())