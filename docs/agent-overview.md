# Agent overview

A read-only view of which agents exist, what they do, where they run and what they cost. Terminal table plus one self-contained HTML file.
Research and engineering use only. It never submits, cancels or writes to a run directory; the only commands it runs are `squeue` and `sacct`.

## What counts as an agent (v1)

1. **Declared agents**: entries of the stage-level `agents:` hook and the campaign-level `agents:` hook in `campaign.yaml` (see `docs/campaign-layering.md`). Inert: nothing launches them.
2. **Stage agents**: one implicit agent per Slurm job of a campaign stage (type `science`). A stage with no job yet shows one
   `not-started` row (or `blocked`, from the stage's `blocked:` field or a false `requires_flag`). Login-mode stages have no Slurm job and no
   row; they appear in the stage graph as `unknown / not tracked`. Claude sessions are not agents here.

`agents.jsonl` (optional, in the run dir) lets anything that really runs an agent report it: the latest line per `agent_id` overrides
the synthesised row, and lines for unknown ids add rows. No writer exists yet.

## Fields

| Field | Values |
|---|---|
| type | `monitor` (watches a run), `infra` (prepares or repairs the environment), `optimizer` (tunes performance or resources), `science` (does or steers scientific work), `helper` (reports, notes, lesson capture). `optimize` is the old spelling of `optimizer`, still accepted |
| intent | one line, at most 160 characters (declared agents); stage agents use the first sentence of the stage description |
| authority | `read-only`, `may-submit`, `needs-approval`; descriptive, nothing enforces it. Stage agents show `needs-approval` when the stage has `needs_approval` |
| where | `login`, `lux_compute`, `lux_k8s`. **Ignite hosts the LLM deployments: it is a dependency (an LLM endpoint) shown in the header, never a placement** |
| state | `running`, `queued`, `waiting-approval`, `blocked`, `done`, `failed`, `not-started`, `unknown` (no Slurm answer and no end event) |

Event shape: [`schemas/agents-event.schema.json`](../schemas/agents-event.schema.json) (`ai4s-agent-event/1`, one line of `agents.jsonl`;
`--jsonl` prints the rows in exactly this shape). Join keys with `tools/hpc/telemetry.sh` output: `slurm_jobid`, `hosts`, `stage_id`,
start/end (UTC) and `source` (`omnistat|none`, with `reason`).

## Sources and how they join

| Source | Gives | Join |
|---|---|---|
| `campaign.yaml` | declared agents, stages, modes, walltime, edges (`required_for_next`), blockers | stage id |
| `squeue -h -u $USER`, `sacct -n -P -X` (finished jobs of the last day; `--since-days N`) | state, nodes, GPUs, elapsed, limit, nodelist | job name map, else telemetry `stage_id`, else job name equals or contains a stage id |
| `<run-dir>/telemetry/<jobid>/{events,heartbeat}.jsonl` | stage id, hosts, source, last heartbeat, mean GPU utilisation | `slurm_jobid` |
| `<run-dir>/agents.jsonl` | agent state reported by the agent | `agent_id` |
| `<run-dir>/**/outcome.json`, `workload.json` | converged, energy, artifact paths (shown when under a directory named like the stage) | stage id |

Job names are mapped to stages in `ai4s_agents/slurm.py` (`DEFAULT_JOB_NAMES`; empty for w-alloy-lux: the hand-run `walloy-kconv` and `walloy-qe1024` jobs belong to no stage since 2026-12-15 and are only counted, or map them with `--job-map walloy-kconv=<stage>`) or with
`--job-map NAME=STAGE`. Slurm times are the cluster's local time and are converted to UTC. A job name that starts with `<mapped name>-` (for example `walloy-qe1024-retry`) belongs to the same stage. Jobs that match no stage are only counted.
sacct on Lux records no GPU TRES; for finished jobs the GPU count is inferred as nodes x devices per node (the jobs are exclusive).

Node-hours: consumed = nodes x elapsed; reserved = nodes x time limit. The burn bar adds what queued and running jobs would still book if they
ran to their limit ("committed"). The cap is `--node-hour-cap N`, else `AI4S_NODE_HOUR_CAP`, else the campaign's optional `node_hour_cap` (X4, 2026-12-08; `campaign_launch.sh` exports that value as `AI4S_NODE_HOUR_CAP` and, for matsim-agents' ledger, as `MATSIM_MAX_NODE_HOURS`; Studio's cap replaces an inherited value). With no cap anywhere nothing is exported.

## Use

```bash
tools/hpc/agent_overview.sh campaigns/w-alloy-lux/campaign.yaml                         # all agents (calls squeue/sacct read-only)
tools/hpc/agent_overview.sh campaigns/w-alloy-lux/campaign.yaml --state running,queued  # what is running now
tools/hpc/agent_overview.sh campaigns/w-alloy-lux/campaign.yaml --type monitor,science  # by type (intent)
tools/hpc/agent_overview.sh campaigns/w-alloy-lux/campaign.yaml --where lux_compute     # by placement
tools/hpc/agent_overview.sh campaigns/w-alloy-lux/campaign.yaml --run-dir "$RUN" --node-hour-cap 600 --html out.html
```

Use `AI4S_PYTHON` for a python with PyYAML and jsonschema (the same one `make check` uses). `--no-slurm` skips squeue/sacct (declared agents and
stage plan only); `--squeue-file`/`--sacct-file` read saved output; `--json` and `--jsonl` are machine-readable; filters combine with AND.
The HTML report has the same data with filter chips, a stage graph by lane (login, Lux compute), the burn bar, and table views.
`--sample-from tools/ai4s_validate/tests/fixtures/agents` adds a section labelled SAMPLE (invented job ids, running/done/failed/waiting states) so the
states can be seen without a live job. Put generated HTML outside the repository.

## v1 limits

- Planned nodes and node-hours for a stage that has not started are not shown: the launch plan keys nodes by workload size, not by stage.
- Login-mode stages and engine-submitted jobs (defect_migration, active_learning pools) are only seen when they carry a telemetry directory, a
  job name that matches, or an `agents.jsonl` line.
- `lux_k8s` is a placeholder placement (no Kubernetes facts are confirmed); nothing maps to it unless an agent declares it.
- A declared agent shows `not-started` until something writes `agents.jsonl`. Lines from `tools/campaign_monitor` carry `origin: observed` and show as their own rows; a line that reuses a declared or stage-job `agent_id` updates that row and keeps its origin.
