# Campaign monitor

One place every agent of a campaign reports to: an append-only event log, an HTTP API, and a single-file dashboard that replays the log.
Research and engineering use only. It never submits or cancels a job and never edits a science input. It writes under its own `--root`
and, when given `--run-dir`, that run dir's `agents.jsonl` (the writer [`agent-overview.md`](agent-overview.md) leaves open).

```bash
tools/hpc/campaign_monitor.sh --root "$RUN/monitor" --host 0.0.0.0 --port 8900 \
  --run-dir "$RUN" --campaign w-alloy-lux --campaign-yaml campaigns/w-alloy-lux/campaign.yaml
AI4S_MONITOR_URL=http://<monitor-host>:8900 tools/hpc/campaign_launch.sh campaigns/w-alloy-lux/campaign.yaml --stage active_learning
```

The default bind address is loopback; compute nodes can post only when `--host` names a reachable address. Set `--token` (or
`AI4S_MONITOR_TOKEN`) to require `X-Campaign-Token` on POST. Reads are not authenticated: do not expose the port beyond the site.

## Who reports

| Source | How | Events |
|---|---|---|
| Engine (matsim-agents) | `campaign_launch.sh` turns `AI4S_MONITOR_URL` into `MATSIM_MONITOR_URL`, `MATSIM_MONITOR_CAMPAIGN` (default: the campaign directory name), `MATSIM_MONITOR_STAGE` and `MATSIM_MONITOR_TOKEN`. Needs an engine pin that has `core/monitor.py`; older pins ignore the variables. | `run.state`, `agent.step.start/end`, `agent.reasoning`, `workflow.phase.start/end` |
| `tools/hpc/telemetry.sh` files | `--run-dir`: the monitor follows `telemetry/<jobid>/{events,heartbeat}.jsonl` | `job.start`, `job.end`, `job.mark`, `job.heartbeat`, step markers as phases |
| Agent overview | `--campaign-yaml`: the monitor runs `ai4s_agents.overview` every 30 s (add `--no-slurm` to skip `squeue`/`sacct`) | `studio.overview`: stage graph, node-hours, and per stage the number of `outcome.json` files and how many say `converged` |

Event shape: [`schemas/campaign-event.schema.json`](../schemas/campaign-event.schema.json). `kind` is open; the dashboard ignores kinds
it does not know. `agent.reasoning` carries the first 2000 characters of an LLM reply; energies and other physics values are not sent.

## API

| Call | Result |
|---|---|
| `POST /api/events` (one event or a list) | `{"ok": true, "stored": N, "refused": [reasons]}`; malformed events are refused one by one |
| `GET /api/events?campaign=NAME&after=SEQ` | up to 5000 events after position `SEQ` |
| `GET /api/campaigns` | name, event count, first and last time per campaign |
| `GET /` | the dashboard (`?campaign=NAME&view=campaign|job|hardware&t=SECONDS`) |

## Not in this version

The Job page's GPU map and the Hardware page stay empty: nothing in Studio reports GPU placement or per-GPU samples yet (that is the
scheduler, health-test and Omnistat-label work). Forwarding to a second monitor off the cluster is also not included.
