"""Campaign monitor: one place every agent of a campaign reports to (research/engineering use only).

An append-only event log per campaign, an HTTP API to post and read events, and a single-file dashboard that replays them. It writes
only under its own `--root` and, when given `--run-dir`, the `agents.jsonl` of that run dir (the writer `docs/agent-overview.md` leaves
open). It never submits or cancels a job and never edits a science input.
"""

from __future__ import annotations

EVENT_SCHEMA = "ai4s-campaign-event/1"
TOKEN_HEADER = "X-Campaign-Token"
