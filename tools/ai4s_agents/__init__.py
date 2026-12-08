"""Agent overview: which agents exist, what they do, where they run, and their live state (read-only; research/engineering use only).

Sources: the campaign's declared `agents:` hooks, one implicit agent per stage Slurm job (squeue/sacct, read-only), optional run-dir
sidecars (agents.jsonl, telemetry/<jobid>/{events,heartbeat}.jsonl, outcome.json). Nothing here submits, cancels or writes to a run dir.
"""

from __future__ import annotations

TYPES = ("monitor", "infra", "optimizer", "science", "helper")  # fixed order: also the categorical colour order in the HTML view
WHERES = ("login", "lux_compute", "lux_k8s")
STATES = ("running", "queued", "waiting-approval", "blocked", "done", "failed", "not-started", "unknown")
AUTHORITIES = ("read-only", "may-submit", "needs-approval")
EVENT_SCHEMA = "ai4s-agent-event/1"
OVERVIEW_SCHEMA = "ai4s-agent-overview/1"
