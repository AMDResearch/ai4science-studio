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
| `tools/hpc/telemetry.sh` files | `--run-dir`: the monitor follows `telemetry/<jobid>/{events,heartbeat}.jsonl` | `job.start`, `job.end`, `job.mark`, `job.heartbeat`, step markers as phases, `omnistat.status` (from the helper's `verify` event: nodes with GPU data and with labels, against the job's node count) |
| Stage jobs | With `AI4S_TELEMETRY=omnistat`, `campaign_launch.sh` and the active-learning fan-out submit each stage job inside `tools/hpc/telemetry_job.sh`, which calls `telemetry.sh` start and stop around the job script. Files go to `<output dir>/telemetry/<jobid>/` unless `AI4S_TELEMETRY_ROOT` is set, so one `--run-dir` covers every job of the campaign. The launcher takes the setting from `telemetry.default` in `sites/lux.yaml` or the campaign, or from a stage's `telemetry: {omnistat: true|false, reason: ...}`; an `AI4S_TELEMETRY` set by the caller overrides it. `campaigns/w-alloy-lux` sets `telemetry.default: omnistat`; the site default stays `none`. Starting Omnistat costs a job about 15 s and its first data arrives after one push interval, so opt out stages whose jobs run a minute or less | Same as the row above, for every stage job |
| Omnistat | `--run-dir`: while a job that started Omnistat through `telemetry.sh` is running, the monitor queries that job's user-mode database (`vm_host` and `port` of the `start` event) every 10 s, staying one push interval (`AI4S_TELEMETRY_PUSH_S`, default 60 s) behind so that every node's samples have arrived; the last push interval of a job is therefore not shown. The monitor must be able to reach that port; a job whose database does not answer is skipped with one log line. | `omnistat.sample`: per GPU (`node/card`) utilization, power, memory used (%) and temperature |
| Agent overview | `--campaign-yaml`: the monitor runs `ai4s_agents.overview` every 30 s (add `--no-slurm` to skip `squeue`/`sacct`) | `studio.overview`: stage graph, node-hours, and per stage the number of `outcome.json` files and how many say `converged` |

Event shape: [`schemas/campaign-event.schema.json`](../schemas/campaign-event.schema.json). `kind` is open; the dashboard ignores kinds
it does not know. `agent.reasoning` carries the first 2000 characters of an LLM reply; energies and other physics values are not sent.

## agents.jsonl

With `--run-dir` the monitor writes `<run-dir>/agents.jsonl` (`ai4s-agent-event/1`) for the agents it sees in events. These lines have `origin: observed`;
the agent overview lists them next to the declared agents (`dft-watch`, `node-hour-watch`) and the Slurm stage-job rows, and they are never counted
in node-hours. An observed line whose `agent_id` equals a declared or stage-job row only adds live state to it. Placement: `infra/<node>` agents and agents
that post from a Slurm job are `lux_compute`; `job: local` is `login`; an event's `where` (envelope or `data`) overrides. The monitor agent itself is
`lux_compute` inside a Slurm allocation and `login` otherwise; set `AI4S_MONITOR_WHERE` (`login|lux_compute|lux_k8s`) and `AI4S_MONITOR_HOST` to override.

## API

| Call | Result |
|---|---|
| `POST /api/events` (one event or a list) | `{"ok": true, "stored": N, "refused": [reasons]}`; malformed events are refused one by one |
| `GET /api/events?campaign=NAME&after=SEQ` | up to 5000 events after position `SEQ` |
| `GET /api/campaigns` | name, event count, first and last time per campaign |
| `GET /` | the dashboard (`?campaign=NAME&view=campaign|job|hardware&t=SECONDS`) |

## Dashboard

A campaign that spans several Slurm jobs, one after another or at the same time, gets a job chooser next to the title (`&job=ID`, or
`&job=all` for the jobs together); the Campaign page always covers the whole campaign.

With Omnistat samples and no scheduler reports, the Job page shows the job's nodes and GPUs coloured by measured utilization, and the
Hardware page shows the per-GPU traces and GPU-hours by workflow phase.

## Not in this version

Nothing in Studio reports which task runs on which GPU, so resource pools, task counts and per-GPU benchmark results are not shown
(that is the scheduler and health-test work). Forwarding to a second monitor off the cluster is also not included.
