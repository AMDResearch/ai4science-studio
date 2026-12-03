# Campaign declaration and site layering

Studio declares and deploys a campaign; the engine (`ORNL/matsim-agents`) owns
the science. Research and engineering use only.

## What lives where

| Studio (this repo) | Engine (matsim-agents, pinned) |
|---|---|
| Which engine campaign/application to run, and the pin | Protocol, target cell, DFT settings, gates, qualification rules |
| Site: Lux scheduler, accounts, containers, hosted-LLM bindings | Agent roles (Python), workflow code |
| Pool sizes: DFT job groups, nodes per job, `max_concurrent`, MLIP GPUs, `dft.enabled` | The resource plan schema and placement checks |
| Stage scripts/launchers (Lux-specific) | Science scripts the stages call |

Studio never overrides physics values: `make check` rejects physics-value keys
(`ecutwfc`, `kpts`, `conv_thr`, `composition`, ...) in campaigns and sites.
Science changes are matsim-agents branches that bump the pin.

## File layout

```
sites/<site>.yaml                  # reusable overlay (schemas/site.schema.json)
campaigns/<name>/campaign.yaml     # declaration (schemas/campaign.schema.json)
tools/hpc/campaign_launch.sh       # dry-run launcher; load_llm_key.sh for stage scripts
tools/ai4s_validate/campaigns.py   # validation (part of `make check`)
tools/ai4s_validate/campaign_render.py  # merge + render env / engine resources plan
```

## Precedence

site overlay < campaign.yaml < CLI environment. A variable already set in your
shell wins over the rendered value (`MATSIM_LLM_MODEL`, `MATSIM_SIF`, ...). The
engine pin, physics values and the account allowlist are not overridable.

## Engine pin

`engine: {repo, commit}` with a full 40-char sha, no submodules. The launcher
runs `git -C "$MATSIM_AGENTS_REPO" rev-parse HEAD` and exits 3 on any mismatch;
it also exits 3 if tracked files are modified (`AI4S_ALLOW_DIRTY_ENGINE=1`
accepts that). Dry-run mode checks the pin too. Bump = edit `engine.commit`.
First pin: `501f117236ad8c7e962e88a7b5c62e947a52fa41` (upstream main, 2026-12-03).

## Accounts and keys

The Slurm account is a per-job parameter, never config: the site names the env
var (`scheduler.account.param: ACCOUNT`) and an allowlist (`ven136`, `csc709`);
the launcher prints `sbatch -A "$ACCOUNT"`. The LLM key comes from
`MATSIM_VLLM_API_KEY` or a file named by `MATSIM_VLLM_KEY_FILE`; only its length
is printed. Stage scripts `source tools/hpc/load_llm_key.sh`.

## LLM bindings and what the engine supports

LLMs are hosted, not launched by Studio. `sites/lux.yaml` declares named
bindings (provider, model id, endpoint, token cap, key source): `muse-spark`
(`http://login1:18181/v1`, cap 32768) and `ml4` (model id `le-chonk`,
`http://login1:18180/v1`, cap 4096, unverified, see open items). The campaign
maps `llm.default`, `llm.roles.<role>` and `llm.stages.<stage>` to binding
names.

At commit 501f117 the engine supports:

- One endpoint per process from env: `MATSIM_LLM_PROVIDER`, `MATSIM_LLM_MODEL`,
  `MATSIM_VLLM_BASE_URL`, `MATSIM_VLLM_API_KEY`, `MATSIM_VLLM_MAX_TOKENS`
  (process-wide; there is no per-server token cap).
- Several named endpoints through the resources plan's `llm` pool (`kind:
  external`, `base_url`, `served_name`, `api_key_env`), exported as the
  `MATSIM_LLM_ENDPOINTS` JSON by `matsim-agents resources serve`. Which workflow
  role uses which server is decided in engine workflow code (e.g. interactive
  chat proposer/critics), not by a generic role map.

Rendering: the `default` binding becomes the env vars above; every referenced
binding becomes an external server in the rendered plan. Only the default
binding's token cap is enforced. Roles/stages are recorded in the campaign for
when the engine can consume them.

## Resources rendering

`resources:` in the campaign (`dft.{enabled,job_groups,nodes_per_job,max_concurrent}`,
`mlip.{gpus,max_concurrent,shares_nodes_with}`) plus the site `node_geometry`
renders to the engine plan (`resources: {launcher, geometry, pools}`, plus
`preview.nodes`) because upstream has no Lux preset. With `dft.enabled: false`
the `dft` pool is omitted and DFT-gated stages (`requires_flag:
resources.dft.enabled`) are refused by the launcher (exit 4). Allocation nodes:
`job_groups * nodes_per_job` when MLIP shares DFT nodes, plus one otherwise.
When `matsim-agents` is on PATH the launcher runs `matsim-agents resources
validate` on the rendered plan; otherwise that check is skipped and printed.

## Validation commands

```bash
make fix && make check          # includes schemas/campaign|site checks
make test                       # tools/ai4s_validate/tests/test_campaigns.py
ACCOUNT=ven136 MATSIM_AGENTS_REPO=/path/to/matsim-agents \
  tools/hpc/campaign_launch.sh campaigns/w-alloy-lux/campaign.yaml --stage offline_checks
PYTHONPATH=tools python -m ai4s_validate.campaign_render campaigns/w-alloy-lux/campaign.yaml resources
```

`check` errors: `campaign-pin`, `campaign-physics-value`,
`campaign-account-hardcoded`, `campaign-site`, `campaign-binding`,
`campaign-stage-id`, `campaign-script`, `campaign-resources`.

## Future (tabled, not implemented)

An `agents:` section in the engine's ApplicationConfig (currently
`extra="forbid"`) mapping roles planner/analyst/executor to model bindings and
limits. Studio's `llm.roles` is shaped to feed it if the engine adds it.
