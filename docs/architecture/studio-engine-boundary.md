# AI4Science Studio and matsim-agents: where the line is

Status: analysis, 2026-12-04. Research and engineering use only. Nothing in this document changes behaviour; it specifies the
boundary, lists where it is blurry today, and orders the work to sharpen it for the planned infrastructure agent.

Abbreviations: **AI4S Studio** = AI4Science Studio (this repo); **engine** = matsim-agents (`ORNL/matsim-agents`), read at the pin
`b09096cf98ca353cd41fad91d5df46834c86f76e`. Evidence is quoted as `path:line`. Engine paths are relative to a checkout at the pin;
AI4S Studio paths are relative to this repo at the base of this branch (`6c89c21`). Perf-branch paths are on
`origin/lux/orbit-inference-perf-mvp` (not merged here).

**Uncertainty, stated once.** (1) The engine was read statically; nothing was executed. (2) The perf branch was read, not run.
(3) Whether `${VAR}` substitution in a resources plan coerces a string to an integer node count was not tested. (4) Whether Omnistat
exports network (NIC) counters on Lux was not verified; the perf skill only documents `rocm_*` metrics. (5) The in-progress
W-alloy cutoff test was not touched; its run directory was not read. Only the finished k4/k6 `pw.out` files were read.

See also: [`docs/campaign-layering.md`](../campaign-layering.md) (the current layering, which this document tightens).

## 1. Purpose, definitions, rule of thumb

**AI4S Studio** is the launchpad. It declares a campaign (which engine commit, which engine application, which stages, which gates),
binds it to a site, and owns everything about WHERE, HOW MANY and WITH WHAT the work runs: cluster, nodes, partitions, accounts, QoS,
modules, containers, environment, LLM endpoints and keys, Slurm submission, monitoring, utilisation telemetry, scaling and retry
policy, and the node-hour ledger. It is the home of the planned infrastructure agent ("perf-agent++").

**The engine** does the science: the protocol, the target system, DFT/MLIP settings and their provenance, input generation, output
parsing into scientific results, convergence and qualification gates, the meaning of "converged", agent roles and their prompts,
and the scientific record of a run.

**Rule of thumb.** If changing it changes what a result MEANS, it is the engine's. If it only changes WHERE, HOW MANY or WITH WHAT the
same calculation runs, it is AI4S Studio's. Operational test: re-run the identical calculation with the other value; if the answer
is the same within the engine's own stated tolerance, the value is AI4S Studio's.

**Where the rule is ambiguous (and the tie-break).**

| Case | Why ambiguous | Tie-break |
|---|---|---|
| SCF solver stability (`mixing_beta`, `mixing_ndim`, `electron_maxstep`) | Same fixed point, but `electron_maxstep` decides whether a result exists and `mixing_beta` changes the path | Third category: a named **numerical-execution profile**. The engine owns the values and records them in provenance; AI4S Studio selects the profile by name. See B1 |
| Walltime / timeout | Infra, but QE `timeout_sec` in an engine config can kill a job the scheduler would have kept | AI4S Studio owns the number; the engine must accept it from outside |
| npool (k-point pools) | Value is infra; the bound (number of irreducible k-points) is science | Engine states `n_kpoints`; AI4S Studio picks npool |
| k-mesh choice vs k-point count | Mesh is science; count drives cost | Engine owns the mesh, exposes the count |
| Which LLM answers a role | Capability of a model changes scientific behaviour | AI4S Studio binds endpoints; the engine declares role requirements (see section 5) |
| "Converged" vs "the process finished" | Both are parsed from `pw.out` | Engine owns converged; AI4S Studio owns process health (exit 134 on Lux, OOM, timeout) |
| Max number of DFT calculations vs node-hours | Both are budgets | Engine owns the scientific count and approval; AI4S Studio owns node-hour spend |
| Timing probes (a copy of an input stopped after 3 SCF steps) | Edits an engine artifact | Allowed only on a key allow-list the engine publishes; output is labelled "not a result" |

## 2. Ownership table

State: CLEAN = one owner, one place. BLURRY = split, duplicated, or on the wrong side. MISSING = no seam exists.
"Target" is the owner after the migration in section 7.

| # | Concept | Target owner | Where it lives today (evidence) | State |
|---|---|---|---|---|
| 1 | Campaign declaration, stage graph | AI4S Studio | `campaigns/w-alloy-lux/campaign.yaml:195-285`; `schemas/campaign.schema.json:298-323` | CLEAN, but the engine also has a "campaign.yaml" (science), same word two meanings |
| 2 | Which engine application/workflow a campaign runs | AI4S Studio selects, engine defines | `campaign.yaml:143-147` names the engine's `examples/fusion_bcc_1024/*`, but `generate_inputs` runs a copy: `prepare-walloy-lux.sh:36` uses `campaign-lux.yaml [deleted 2026-12-08]` | BLURRY (declaration and execution disagree) |
| 3 | Physics values (cutoffs, k-mesh, smearing, conv_thr, composition, magnetism) | Engine | Engine: `examples/fusion_bcc_1024/campaign.yaml`. Copy in AI4S Studio: `campaign-lux.yaml [deleted 2026-12-08]:94-102` | BLURRY (copy of engine science in AI4S Studio) |
| 4 | DFT input generation (`pw.in`) | Engine | Engine `full_supercell_campaign.py` (`prepare_campaign`), exposed as the verb `matsim-agents dft prepare kconv|campaign`; `prepare-walloy-lux.sh` calls the verb with an allow-listed overlay (PR B #168, merged into ORNL main 2026-12-08, pinned at 052a62a; the Python import and the `AI4S_PREPARE_LEGACY=1` fallback were removed 2026-12-14) | CLEAN (the verb is the only path) |
| 5 | SCF solver settings | Engine profile, AI4S Studio selects | `apply_scf_overrides.py:31-33` (0.1 / 12 / 150) patches `pw.in` after generation. Engine writes `electron_maxstep=200` hard-coded (`qe_relax.py:473`); engine `QEControls` has no field for it (`full_supercell_campaign.py:119-135`), while `QEBackendConfig.extra_electrons` exists (`backends/dft/config.py:147`) | RESOLVED 2026-12-04 on the engine side (PR content in handoff-staging/SCF-PROFILE-2026-12-04.md): named profile `hard-metal-conservative`; AI4Science Studio selects it with `engine.scf_profile` and no longer patches `pw.in` (`apply_scf_overrides.py` deleted). Pending: the engine PR to upstream and the electron_maxstep 150 vs 200 decision |
| 6 | Pseudopotential identity (set, hashes) | Engine | `deployments/common/pseudopotentials/pslibrary-1.0.0-pbe-paw.yaml`; `campaign-lux.yaml [deleted 2026-12-08]:70-81` | CLEAN for identity |
| 7 | Pseudopotential location on disk | AI4S Studio | `campaign.yaml:181-185` default is a per-user path under `/lustre/orion/csc709/proj-shared/ashwinaji/...` (was ven136 until 2026-12-04; historical, degraded 2026-12) | BLURRY (site literal in a campaign) |
| 8 | Success / convergence criteria | Engine | Engine `parse_pw_stdout` (`qe_relax.py:673-748`: `job_done`, `converged`). AI4S Studio re-implements in `lux-qe-env.sh:47-56` (`lux_pw_ok`: greps "convergence has been achieved", "JOB DONE", error markers) | BLURRY (two parsers) |
| 9 | Process health (exit 134 from Lux's debug Open MPI, OOM, timeout) | AI4S Studio | `lux-qe-env.sh:43-56`; `qe_1024_job.sbatch:45-51`; engine treats return code as data (`qe_relax.py:799`, `process.py:17` timeout = 124) | CLEAN in intent, mixed into row 8 |
| 10 | Approval gates | Shared by contract | Scientific (before DFT, retrain, promote): engine `core/contracts.py:60-65`. Spending: AI4S Studio `needs_approval` (`campaign.yaml:262,275,285`), `.claude/commands/run-campaign.md` step 4 | BLURRY (two ledgers, see B9) |
| 11 | Node count | AI4S Studio | Declared: `campaign.yaml:158-163` (`job_groups 8 x nodes_per_job 1`, the E3 shape). Used: launcher `campaign_launch.sh:128`; wrapper defaults `submit-qe-kconv-lux.sh:13` (1), `submit-qe-1024-lux.sh:12` (8); `#SBATCH -N` in `qe_kconv_job.sbatch:21`, `qe_1024_job.sbatch:15`; ad-hoc `NODES=3` env in the run log. Engine too: `slurm.nodes: 8` (`campaign-lux.yaml [deleted 2026-12-08]:109`), pool `nodes: 16` (`examples/active_learning/e3_qe_mace.yaml:78`) | BLURRY (five homes) |
| 12 | Ranks per node / per device | AI4S Studio | `RANKS_PER_NODE:-8` (`lux-qe-env.sh:89`), `GPUS_PER_NODE:-8` (`lux-gpu-bind.sh:96`), site `devices_per_node: 8` (`sites/lux.yaml:24`), schema `ranks_per_device` (`campaign.schema.json:254`), engine `DFTPoolSpec.ranks_per_device` (`placement.py:152`) | BLURRY (three copies of "8") |
| 13 | npool | AI4S Studio value, engine supplies k-point count | `qe_kconv_job.sbatch:39`, `qe_1024_job.sbatch:38`. The engine wrapper contract has no npool (`backends/dft/qe.py:141-150`) | BLURRY / MISSING seam |
| 14 | Walltime | AI4S Studio | Stage `walltime` (`campaign.yaml:251`, schema `campaign.schema.json:318`); wrapper defaults `submit-qe-kconv-lux.sh:14` (04:00:00, campaign says 02:00:00); engine `slurm.walltime` (`campaign-lux.yaml [deleted 2026-12-08]:110`), `timeout_sec: 7200` (`backends/dft/config.py:151`), `slurm_jobs.py:39` (2 h max) | BLURRY |
| 15 | Partition | AI4S Studio | `sites/lux.yaml:10`; hard-coded `#SBATCH -p batch` (`qe_kconv_job.sbatch:20`, `qe_1024_job.sbatch:14`); launcher uses the site value (`campaign_launch.sh:126,208`) only for `sbatch` mode | BLURRY |
| 16 | Account | AI4S Studio (per-job parameter) | `sites/lux.yaml:15-17`; launcher `campaign_launch.sh:101-113`. Literal `account: ven136` in `campaign-lux.yaml [deleted 2026-12-08]:106`; engine example has `account: LRN110` (`examples/fusion_bcc_1024/campaign.yaml:70`) | CLEAN in the launcher, BLURRY in the copied config (the validator never scans it, B2) |
| 17 | QoS | AI4S Studio | Optional `QOS` in wrappers (`submit-qe-kconv-lux.sh:15`); `qos: normal` in `campaign-lux.yaml [deleted 2026-12-08]:107`; engine default `qos="debug"` (`execution/slurm_jobs.py:114`) | BLURRY |
| 18 | Modules and containers | AI4S Studio | Modules: `lux-qe-env.sh:16-21` (not in `sites/lux.yaml`, which has no modules key); containers `sites/lux.yaml:31-64`. Engine duplicates modules in `deployments/lux/launchers/run-pw-gpu-lux.sh:57-62` | BLURRY (modules not in the site file) |
| 19 | Env: OMP, UCX, UCC, HSA, offload | AI4S Studio | `lux-qe-env.sh:72-83` (inside a bash function, not in the site file) | CLEAN owner, wrong place |
| 20 | GPU binding | Shared by contract | Engine computes a device mask (`placement.py:223-256`: `MATSIM_DEVICE_MASK`, `MATSIM_NODE_DEVICES`); AI4S Studio binds by `SLURM_LOCALID` (`lux-gpu-bind.sh:96-98`) and ignores the mask | BLURRY |
| 21 | LLM endpoints, models, keys, token caps | AI4S Studio | `sites/lux.yaml:73-111`; `campaign_render.py:306-309`. Engine reads provider/url/cap/key from env (`backends/llm/provider.py:604,620,626`) but the model only as a function argument (`provider.py:605`) | PARTIAL (B6) |
| 22 | Agent roles: semantics and prompts | Engine | `src/matsim_agents/agents/roles/{planner,analyst,executor}.py`. AI4S Studio also holds prompts: `examples/e3_mlip_lux_phosphorene.py:150-160` | BLURRY (B3) |
| 23 | Role-to-model mapping | AI4S Studio binds, engine declares needs | `llm.roles` is recorded, not consumed (`docs/campaign-layering.md:77-80`); the engine holds one model for the whole graph state (`agents/state.py:83-85`) | MISSING seam (section 5) |
| 24 | MLIP / training pool sizes | AI4S Studio | `campaign.yaml:164-170`; engine pool schema `placement.py:146-167` | CLEAN |
| 25 | MLIP/training science (checkpoint, fmax, epochs, strain catalogue, rounds) | Engine | AI4S Studio hosts these: `e3_mlip_lux_phosphorene.py:70-130` (`fmax=0.02`, strain catalogue, `ROUNDS = 3`), `run_e3_mlip_lux.sh:52,55` | BLURRY (B3) |
| 26 | Slurm submission | AI4S Studio | AI4S Studio: `campaign_launch.sh:207-237`, wrappers. Engine also submits: `execution/slurm_jobs.py:161-186` | BLURRY (B4) |
| 27 | Job monitoring | AI4S Studio | None systematic (manual `sacct`; perf launcher polls `sacct` every 30 s, `agents/launcher.md:174` on the perf branch). Engine `slurm_jobs.refresh_manifest` (`:324`) | MISSING in AI4S Studio |
| 28 | Telemetry / utilisation | AI4S Studio | Perf branch: Omnistat + VictoriaMetrics. Engine: `deployments/common/qe_gpu_telemetry.py:15-20` (rocm-smi sampling, "frontier", "lux") | BLURRY (engine has a piece) |
| 29 | Retry / scaling policy | AI4S Studio | Engine `slurm_jobs.py:280-322` (retry once with diagnosis, 8 GPUs and 2 h caps at `:38-39`); AI4S Studio none | BLURRY / MISSING |
| 30 | Result storage, scientific provenance | Engine | Engine `execution/run_directory.py:76-78` (`request.json`, `resolved_config.json`, `provenance.json`) | CLEAN |
| 31 | Execution provenance (job ids, nodes, node-hours, env, measured resources) | AI4S Studio | Perf branch `tools/ai4s/records.py:53-80` (`new_run_record`, `slurm_job_ids`, `nodes`) | PARTIAL, not wired to the layered campaigns |
| 32 | Engine pin | AI4S Studio | `campaign.yaml:145`; `campaign_launch.sh:77-94` | CLEAN |
| 33 | Offline-check selection (which engine tests = "offline") | Engine | `stages/offline_checks.sh:11-12` lists three test files | BLURRY |
| 34 | Node-hour budget | AI4S Studio | Engine `execution/budget.py:1-9`, `core/contracts.py:57` (`max_node_hours`) | BLURRY (B9) |
| 35 | Performance scaling agent (plans 1-node and 2-node trials, reads memory, compute and network signals, recommends nodes, ranks, npool and threads) | AI4S Studio | Not written. Related today: rows 11 to 13 and 29; known Lux facts in `recipes/e3-qe-lux/QE-LAUNCH-FIX.md`; perf branch `origin/lux/orbit-inference-perf-mvp` (`tools/ai4s`) holds the runner it would reuse | PLANNED, not added. Proposes only; submits nothing without user approval; never changes physics values |
| 36 | Performance analysis agent (reads finished job logs, writes measured-versus-expected summaries) | AI4S Studio | Not written. Existing `ai4science-perf-analysis` skill and the run logs | PLANNED, not added |
| 37 | Node and network preflight agent (node health, GPUs, RCCL allreduce, memory-registration check, gate before a large job) | AI4S Studio | Not written. A first manual preflight is under way for the 1,024-atom probe retry | PLANNED, not added. A failed check means do not launch |
| 38 | Campaign runner agent (dry run, pin check, approval gates, submit approved stages, state-only polling) | AI4S Studio | Not written as an agent. Today: `campaign_launch.sh` and `.claude/commands/run-campaign.md` (rows 26 and 27) | PLANNED, not added |
| 39 | Run reporter agent (logs to HTML report and status text) | AI4S Studio | Not written as an agent. Today: hand-built reports and the status text in `campaign.yaml` | PLANNED, not added |
| 40 | Lesson capture agent (the CLAUDE.md lesson-capture rule: fix, propagate, document) | AI4S Studio | Not written as an agent. Today: the rule in `CLAUDE.md` and manual propagation | PLANNED, not added |

Rows 35 to 40 are infrastructure-side. matsim-agents keeps the physics values and the science judgement they depend on. They are listed so the line is settled before any agent is built. The `agents:` campaign-schema proposal stays tabled and lands last (section 7).

Since 2026-12-07 the inert `agents:` hook and a read-only overview exist (`tools/ai4s_agents`, [agent-overview.md](../agent-overview.md)). The overview lists declared agents (the five types monitor, infra, optimizer, science, helper) and the Slurm job of each running or queued stage, with placement, state, node-hours and heartbeat. It is the first consumer of rows 35 to 40's data and implements none of those agents: all six stay PLANNED, not added. The overview is Studio-side telemetry (rows 27, 28, 31) and reads no engine internals.

## 3. Blurry spots

Effort: S = a day or less, M = a few days, L = a week or more including review. "Lands in" says which repo changes.

### B1. The Lux SCF exception (AI4S Studio edits engine output) - RESOLVED 2026-12-04 (option 1 implemented; status below the section text)
- Crossing: AI4S Studio to engine. `apply_scf_overrides.py:31-33` rewrites `&ELECTRONS` of generated `pw.in` (mixing_beta 0.1, mixing_ndim 12, electron_maxstep 150), after `prepare_campaign`. Its own `FORBIDDEN` set (`:36-39`) is a physics-key taxonomy that belongs to the engine.
- Why it matters for the infra agent: the agent will modify inputs for probes (electron_maxstep 3). Two unrelated writers of `&ELECTRONS` with no shared allow-list will eventually collide; today nothing stops a probe from touching physics.
- Fact worth a decision: the engine default is `electron_maxstep=200` (`qe_relax.py:473`), so the AI4S Studio value 150 is lower, not higher.
- Fix: engine adds a solver-profile mechanism: either pass-through `qe.extra_electrons` in `QEControls` (the AL-path `QEBackendConfig` already has it, `config.py:147`) or named profiles (`scf_profile: default | large-metal-gpu`). AI4S Studio's campaign selects the name; the engine writes the values and records them in provenance. The engine also publishes `probe_allowed_keys` (section 4.1).
- Lands in: engine PR (S to M); AI4S Studio deletes `apply_scf_overrides.py` after the pin bump (S). Interim: keep the tool, add the validator rule R2 and record the profile name in the run record.
- Status 2026-12-04: done as the named-profile option. Engine: `backends/dft/qe_scf_profiles.py` (`default`, `hard-metal-conservative`), `qe.scf_profile` in `QEControls`, `FullSupercellCampaign.with_scf_profile`, `--scf-profile` in `scripts/qe_kpoint_convergence.py prepare`. AI4Science Studio: `engine.scf_profile` in `campaign.yaml`, exported as `AI4S_SCF_PROFILE`; `apply_scf_overrides.py` and the Lux SCF keys in `config/camp'-lux.yaml` removed. Not done: the engine-published `probe_allowed_keys` (probe copies in the runbook are hand edits labelled not-a-result), and the engine PR to upstream.

### B2. AI4S Studio carries full copies of engine science config
- Crossing: engine to AI4S Studio. `application-lux.yaml [deleted 2026-12-08]` (30 lines) and `campaign-lux.yaml [deleted 2026-12-08]` (89 lines) contain target composition, cutoffs, k-mesh, `conv_thr`, `mixing_beta`, magnetism, pseudopotential names, and a `slurm:` block with a literal `account: ven136` (`:106`).
- Why it matters: (a) the campaign declares the engine's file (`campaign.yaml:146-147`) but `generate_inputs` uses the copy, so the pin does not describe what runs; (b) the validator only scans `campaign.yaml` and `sites/*.yaml` (`tools/ai4s_validate/campaigns.py:217-227`), so physics keys and an account literal in `config/` pass `make check`; (c) a pin bump silently leaves the copy behind (the run log confirms it had to be diffed by hand).
- Fix: do not copy. Ask the engine for an overlay mechanism (`--set` of a documented, allow-listed key set or an env-substituted config) so the Lux deltas are the solver profile (B1) and site paths only. Until then keep the copy but generate it: a script that takes the engine file at the pin and applies the listed deltas, with a CI check that the generated file equals the committed one.
- Lands in: AI4S Studio (M) plus engine (S, same PR as B1).

### B3. Science drivers live in AI4S Studio
- Crossing: engine to AI4S Studio. `material_science/models/matsim-agents/examples/e3_mlip_lux_phosphorene.py` (516 lines) holds the phosphorene generation catalogue (`:100-108`), optimizer settings (`fmax=0.02`, `maxiter=500`, `:118-130`), SOAP duplicate rule (`:73-80`), `ROUNDS = 3` (`:81`) and the LLM prompt (`:150-160`). `nb2o5_iterative_discovery.py` (294 lines) has `fmax=0.05` (`:120`), SOAP `r_cut=6.0` (`:192`). `run_e3_mlip_lux.sh:52,55` sets structures per round (8) and rounds (3).
- Why it matters: these are science decisions made where the engine's provenance and tests do not see them, and they track engine code by comment ("mirroring production.py"). The infra agent cannot reason about an MLIP campaign whose shape is inside a script.
- Fix: the engine exposes these loops as configurable entry points (the E3 protocol already exists engine-side as `benchmarks/e3/*`); AI4S Studio keeps only the Lux launch wrapper (login/compute split, MIOpen cache, overlay binds). Until then mark the two scripts as "science mirrored from the engine" and diff them against the pin in CI.
- Lands in: engine (L: needs a callable entry point), AI4S Studio (M).

### B4. The engine submits Slurm jobs itself
- Crossing: AI4S Studio's job done by the engine. `execution/slurm_jobs.py:161-186` builds `sbatch -A -q -p -N -t`; defaults `qos="debug"` (`:114`), a 2 h cap "the debug QoS wall-time limit on this system" and 8 GPUs "the GCDs of one Frontier node" (`:38-39`). Callers: `backends/external/lammps/runner.py:19`, `spectra_pka/runner.py:19`, `workflows/numerical_convergence.py:391,423`, `workflows/exploration/dispatch.py:22`. `numerical_convergence.Resources` carries `account`, `qos`, `partition`, `time_limit` (`:104-114`) and the engine's own convergence YAMLs embed `/lustre/orion/lrn110/...` and `account: LRN110` (`examples/qe_convergence/frontier_cr_magnetic.yaml:38-49`).
- It contradicts the engine's own text: "does not submit nested scheduler jobs" (`docs/distributed-dft-dispatch.md:3-4`) and the non-goal "submitting or resizing scheduler allocations" (`docs/resource-dispatch.md:56-58`).
- Why it matters: the infra agent must be the only submitter to hold a node-hour ledger and a concurrency cap. A second submitter invisibly spends budget.
- Fix: a `Submitter` protocol in the engine (the existing `ExecutionPlatform`, `execution/__init__.py:25-49`, is the right shape; grep found no caller outside `iri.py`). `slurm_jobs` becomes one implementation; AI4S Studio provides another that routes through the ledger. Engine configs stop carrying account, qos, partition.
- Lands in: engine (M to L). Interim: AI4S Studio does not run `numerical_convergence` submit paths on Lux; the convergence runs use AI4S Studio wrappers.

### B5. Node count and walltime have no single home
- Crossing: inside AI4S Studio. Five places (table row 11). The decisive fact: in wrapper mode the launcher forwards only `ACCOUNT` and `SUBMIT=1` (`campaign_launch.sh:234-236`), not `--nodes` or `--time`; `campaign.yaml` says `job_groups 8 x nodes_per_job 1` (the E3 shape) while the 128-atom jobs were hand-launched with `NODES=3 NPOOL=24 ...` environment, and `#SBATCH -p batch -N ...` is hard-coded in the job scripts.
- Why it matters: the infra agent's output must land in exactly one place that every job path reads, or its decisions are decoration.
- Fix: one rendered launch plan per stage (`launch-plan.json`, section 4.2). `campaign_render.py` produces it, the launcher passes its path to wrappers, wrappers read `NODES/NPOOL/RANKS_PER_NODE/WALLTIME/MEM` from it, and `#SBATCH -N/-p/-t` lines are removed from the job scripts (the launcher passes them on the command line). Add `npool`, `walltime`, `mem` to `resources.dft` in the schema.
- Lands in: AI4S Studio (M).

### B6. LLM binding by environment is partial
- Crossing: contract gap. AI4S Studio exports `MATSIM_LLM_PROVIDER`, `MATSIM_LLM_MODEL`, `MATSIM_VLLM_BASE_URL`, `MATSIM_VLLM_MAX_TOKENS` (`campaign_render.py:306-309`). The engine library reads the provider, URL, cap, key and timeouts from env (`provider.py:604,620,626,631,636`) but takes the model only as an argument with a built-in default (`provider.py:605`); `MATSIM_LLM_MODEL` is consumed by `benchmarks/portability/*` and by `cli/resources.py:220` (which sets it), not by `get_chat_model`. The CLIs take `--llm-model` (`cli/objective.py:91`).
- The engine's `resources serve` is a second owner of the LLM server lifecycle ("matsim-agents owns the LLM server lifecycle", `docs/resource-dispatch.md` goal 3; `cli/resources.py:160-226`), while AI4S Studio's position is "hosted, not launched".
- Why it matters: the infra agent needs its own model (AI4S Studio side) and engine agents need theirs; one process-wide env tuple cannot carry two.
- Fix: (a) AI4S Studio stage scripts pass `--llm-model` explicitly from the rendered binding (S, AI4S Studio); (b) engine `get_chat_model` also reads `MATSIM_LLM_MODEL` (S, engine); (c) the infra agent takes its binding from the site file, not from the engine env (section 6); (d) keep `resources serve` for engine-managed vLLM, but external servers only on Lux.
- Lands in: AI4S Studio (S) and engine (S).

### B7. Two QE launch seams in the engine, and AI4S Studio bypasses both
- Seam 1 (AL, `QEBackend`): `bash <pw_wrapper> <work_dir> <pw_bin> <input> <nodes> <ranks_per_node> <threads_per_rank>` with `MATSIM_ASSIGNED_NODES`, `MATSIM_DEVICES_PER_NODE`, `MATSIM_DEVICE_MASK`, `MATSIM_NODE_DEVICES` (`backends/dft/qe.py:141-150`, `placement.py:223-256`).
- Seam 2 (relaxation, `run_pw`): `MATSIM_QE_LAUNCHER` or a `launcher` list with `{nodes} {ranks_per_node} {threads_per_rank} {input} {work_dir}` placeholders and `MATSIM_QE_LAUNCHER_APPEND_FLAG` (`workflows/relaxation.py:59,93-125`; `qe_relax.py:770-807`; `capabilities.py:65`).
- AI4S Studio's W-alloy DFT stages use neither: `submit-qe-kconv-lux.sh` calls `sbatch` on its own job script and `lux_srun_pw` runs `srun ... pw.x` directly (`lux-qe-env.sh:69-92`). The engine is used only to prepare inputs and to analyze (`qe_kpoint_convergence.py analyze`).
- Why it matters: only an engine-dispatched job can be re-planned by the infra agent without editing scripts; a bypass has to be re-planned by hand.
- Fix: AI4S Studio provides one wrapper that implements seam 1 (and is what seam 2 points at). Its body is today's `lux_srun_pw`. The engine's `pw_wrapper` path in a config then points at the AI4S Studio wrapper through an env substitution. Contract in section 4.3.
- Lands in: AI4S Studio (M). Engine: unify the two seams (S to M, optional).

### B8. Two parsers decide "the calculation succeeded"
- `lux_pw_ok` (`lux-qe-env.sh:47-56`) and `check-pw-out.sh` decide science success (convergence achieved) in bash; the engine decides it in `parse_pw_stdout` (`qe_relax.py:673-748`). They can diverge after a pin bump. Status 2026-12-08 (X3, interim pin 966ea41b): the job scripts write matsim-agents' `outcome.json` (`dft write-outcome`) and `lux_converged` compares its `scf_converged` with the grep, logging `LUX-VERDICT-MISMATCH` on disagreement; the grep verdict still decides for this cycle.
- Fix: split. AI4S Studio keeps process health (JOB DONE printed, no MPI/UCX failure marker, exit code 134 tolerated on Lux). Convergence comes from the engine parser; AI4S Studio calls it (or reads the engine's per-calc outcome file, section 4.4).
- Lands in: AI4S Studio (S).

### B9. Two budget and approval ledgers
- Engine: `ComputeBudget.max_node_hours` "checked between formula runs" (`core/contracts.py:44-57`), a node-hour ledger for the hierarchical campaign (`execution/budget.py:1-9`), `ApprovalPolicy` (`:60-65`). AI4S Studio: `needs_approval` booleans (`campaign.yaml:262,275,285`) and a prose gate (`run-campaign.md` step 4).
- Why it matters: the infra agent decides spend. If the engine also stops at its own node-hour number, the agent can be right and blocked, or the engine can overspend what the agent approved.
- Fix: scientific approval stays in the engine (should this calculation be done). Node-hour spend belongs to AI4S Studio: the infra agent keeps the authoritative ledger fed by `sacct`; AI4S Studio passes a cap into the engine (`max_node_hours` from env or CLI) and the engine reports consumption in its outcome file. The two never disagree because the engine's cap is derived from the AI4S Studio ledger.
- Lands in: AI4S Studio (M), engine (S: accept the cap from outside).

### B10. The engine's resources plan sits inside science config and cannot be injected
- `ALConfig.resources` is a required field of the science config (`workflows/active_learning/config.py:610-617`); examples hard-code `nodes: 16, devices: 4` (`e3_qe_mace.yaml:78`) and `preset: frontier` (`al_config.example.yaml:163`). `al run` takes only the config path (`cli/active_learning.py:50-67`); only `chat` has `--resources` (`cli/interactive.py:32`). AI4S Studio renders a plan (`campaign_render.py:207-276`) that is today only validated (`campaign_launch.sh:197-202`), because the `active_learning` stage script is a TODO (`campaign.yaml:282`).
- The engine has no Lux preset (`presets.py:65-130`: perlmutter, frontier, aurora); AI4S Studio supplies the geometry from `sites/lux.yaml:22-29`, whose `cores_per_node` and `device_memory_gb` are marked unverified.
- Fix: engine adds `--resources <plan>` to `al run` and the workflow entry points (or `MATSIM_RESOURCES_PLAN`), overriding the embedded block; AI4S Studio verifies the Lux geometry once (`scontrol show node`, `rocm-smi`) and sets `verified: true`.
- Lands in: engine (S to M); AI4S Studio (S).

### B11. The engine's `deployments/` tree mixes science data, reference scripts and site scripts
- 331 files; 87 contain `#SBATCH` (`grep`); Frontier jobs hard-code `-p batch -q debug`. `deployments/common/` holds both infra (`runtime-env.sh`) and science (`qe-protocols.yaml`, pseudopotential manifests). `deployments/README.md:3-5` says runtime Python must not import from the tree, yet configs reference wrappers inside it (`e3_qe_mace.yaml:31`). `deployments/lux/` has seven files, including a Lux QE launcher (`launchers/run-pw-gpu-lux.sh`) that sets `OMP_*` but not the settings AI4S Studio had to find (no `UCX_IB_GPU_DIRECT_RDMA=no`, no `OMPI_MCA_coll_ucc_enable=0`, no step `--mem=0`, no npool; it uses `--gpus-per-task=1`, `:101`).
- AI4S Studio ships a parallel tree, `campaigns/w-alloy-lux/deployments-lux/`, shaped like the engine's.
- Why it matters: two Lux launchers with different validated settings will diverge; the infra agent needs exactly one.
- Fix: policy only, since upstream cannot be policed from here: AI4S Studio is the owner of every Lux launch setting; the engine's `deployments/lux/launchers` is reference material. Move `deployments-lux/` out of a campaign folder to `sites/lux/` (shared by all campaigns), and declare modules and launch env in the site schema (B12). Ask upstream to demote or parameterise the engine Lux launcher.
- Lands in: AI4S Studio (M); engine (negotiation, S).

### B12. Site facts live in bash, not in the site file
- `sites/lux.yaml` has no `modules`, no launch env, no memory facts. They are in `lux-qe-env.sh:16-21,72-83`: module names, `OMP_NUM_THREADS=1`, `OMPI_MCA_coll_ucc_enable=0`, `UCX_IB_GPU_DIRECT_RDMA=no`, `LIBOMPTARGET_AMDGPU_MAX_ASYNC_COPY_BYTES=0`, `HSA_XNACK=0`, `srun --mem=0` (Lux has `ConstrainRAMSpace=yes` and a 24062M-per-CPU default).
- Why it matters: the infra agent reasons about memory headroom; the cap it must respect is a site fact that should be machine-readable.
- Fix: extend `schemas/site.schema.json` with `modules:`, `launch.env:`, `launch.srun_flags:`, `memory: {per_cpu_default_mb, step_mem_flag}`; the bash helper reads them (rendered env), not the other way round.
- Lands in: AI4S Studio (M).

### B13. Stage scripts pass science arguments and call engine internals
- `higher_level_dry_runs.sh:7-8,13,28-29,33` (`resources plan ... --nodes 2`, `magnetic generate ... --structure-id pristine`, an example YAML path); `offline_checks.sh:11-12` (pytest file list); `prepare-walloy-lux.sh:5-8` (mesh semantics k4/k6/k8), `:47-54` (imports `FullSupercellCampaign`, `prepare_campaign`), `:55-60` (knows that `neb_*` directories are not SCF); `qe_1024_job.sbatch:33-35` (asserts `nat` is 10xx and a K_POINTS card exists); `qe_kconv_job.sbatch:40` default meshes `4 6 8`.
- Fix: the engine offers stable CLI verbs for "prepare campaign", "prepare k-convergence", "offline checks" and returns a manifest of prepared calculations (path, kind, workload descriptor). Stage scripts then only call verbs and read the manifest. Pre-flight assertions about the cell (`nat`) move into the engine's gate.
- Lands in: engine (M), AI4S Studio (S).

### B14. The validator is blind outside two file types
- `tools/ai4s_validate/campaigns.py:17-26` knows 30 physics keys but scans only `campaign.yaml` and `sites/*.yaml` (`:217-227`). `.sh`, `.sbatch`, `.py`, `config/*.yaml` are unchecked. Specified rules are in section 7.2.
- Lands in: AI4S Studio (S each).

### B15. Two campaign formats and a "never nest sbatch" runner
- The perf branch runs `schema_version: "1"` campaigns (`kind: task|agent`) through `tools/ai4s` with its own LLM config (`AI4S_LLM_PROVIDER/MODEL/ENDPOINT`, `tools/ai4s/llm.py:53-63`), while the layered format is `schema_version: "2"` with site bindings. The runner refuses `sbatch` by design (`tools/ai4s/runner.py:46`) and agents may not submit (`stages.py:215`; `agents/perf-report/agent.yaml:17` `submit_jobs: false`).
- Why it matters: the infra agent has to submit trial jobs; that is a policy exception that must be explicit, not a workaround of the runner.
- Fix: keep the in-allocation runner as is; add a separate, ledger-gated submit tool for the infra agent (section 6). Make the perf-branch LLM config read the site bindings so there is one LLM binding system.
- Lands in: AI4S Studio (M).

## 4. The contract

Five interfaces. "Today" = exists / partial / missing. Each gives the smallest viable shape. AI4S Studio reads science artifacts and never writes science values.

### 4.1 Workload descriptor (what a DFT job IS)

Today: **partial**. AI4S Studio can already derive most fields by parsing `pw.in` and the UPF headers (reading, not owning). QE prints the rest in the `pw.out` header: for the 128-atom inputs, `number of k points= 36` (k4) and `112` (k6), `number of electrons = 1756`, `number of Kohn-Sham states= 1054`, FFT grids 270^3 dense and 160^3 smooth, and `Estimated max dynamical RAM per process > 55.24 GB` (measured per-rank RSS at that point was 23 to 28 GB, but the sacct step MaxRSS peak is 57.8 GB, so the estimate is about 1.0x, not 2x: 128-atom k4 estimate 55.2 GB vs MaxRSS 57.8 GB, and 140/1680 estimate 93.3 GB vs 91.4 GB; the 1,024-atom estimate of 209.5 GB/rank was within 3 % of a fit to the other shapes, its peak is unmeasured; do not apply a 2x discount; the SCF-solver-profile work that fixed the 128-atom convergence settings is already done, see row 5 of the boundary table and the status note on the named profile `hard-metal-conservative`). The engine does not emit a descriptor.

Smallest viable shape: the engine writes a sidecar next to every prepared input, `<calc>/workload.json`, and lists them in its prepare manifest.

```json
{
  "schema": "ai4s-workload/1",
  "engine_commit": "<40 hex>", "calc_id": "pristine_nonmagnetic", "code": "qe", "task": "scf",
  "input": {"path": "pw.in", "sha256": "..."},
  "system": {"n_atoms": 1024, "species": {"W": 640}, "n_electrons": 0, "nspin": 1,
             "magnetic": false, "hubbard": false, "volume_A3": 0.0},
  "numerics": {"ecutwfc_ry": 180.0, "ecutrho_ry": 2160.0, "kmesh": [3,3,3],
               "n_kpoints": 14, "smearing": "mv", "forces": true, "stress": true},
  "pseudopotentials": [{"element": "W", "file": "W.pbe-spn-kjpaw_psl.1.0.0.UPF", "sha256": "...", "z_valence": 14, "paw": true}],
  "probe_allowed_keys": ["electron_maxstep", "outdir", "disk_io"]
}
```

Rules: fields are copies of what the engine already decided; AI4S Studio never edits them. `n_kpoints` is the irreducible count (null if unknown); `probe_allowed_keys` is the engine's allow-list for timing probes (the only way AI4S Studio may alter an input). A first version of the infra agent does not need this file (it can parse); it needs it for stability across engine pins, VASP, and NEB. Lands in: engine (S).

### 4.2 Resource request and plan

Today: **partial**. The engine's `ResourcePlan` (`placement.py:347-430`) already is the "answer" format: `resources: {preset|geometry, launcher, pools: {dft: {nodes, devices, nodes_per_job, ranks_per_device, threads_per_rank, max_concurrent, share_with}}}`, resolved to a `Placement` and written as `placement.json`. AI4S Studio already renders it (`campaign_render.py:207-276`). It has no field for walltime, npool, per-rank memory, partition, account, which are allocation-layer facts the engine must not need.

Mapping:

- Engine asks (new, optional, read-only): a `ResourceHint` per pool, `{pool: dft, jobs: N, per_job: {workload: <workload.json path>, wants: "k-point parallel"}, max_concurrent_desired}`. It states demand; it never states nodes.
- AI4S Studio answers with the existing `resources:` block (nodes, devices, `nodes_per_job`, `ranks_per_device`, `threads_per_rank`, `max_concurrent`) plus a sidecar `launch-plan.json` (AI4S Studio owned) that carries what the engine does not model:

```json
{ "schema": "ai4s-launch/1", "stage": "dft_128atom_test", "site": "lux", "partition": "batch",
  "nodes": 3, "ranks_per_node": 8, "threads_per_rank": 1, "npool": 24,
  "walltime": "02:00:00", "mem": "0", "env_profile": "lux-qe-gpu",
  "budget": {"node_hours_cap": 4.0}, "decided_by": "infra-agent|human", "evidence": ["<run-record paths>"] }
```

- Injection seam (missing in the engine): `--resources <plan>` for `al run` and the other workflow entry points, or `MATSIM_RESOURCES_PLAN` (B10). Today `${VAR}` substitution inside the plan (`placement.py:395-402`, `execution/variables.py:1-12`) is the only way to inject values without editing the file.
- Not mapped on purpose: walltime and npool stay out of `ResourcePlan` (they are allocation concerns). The engine's `timeout_sec` (`backends/dft/config.py:151`) must be settable from outside so the engine never kills a job the scheduler would keep.

### 4.3 Launcher and executor interface (start, poll, cancel)

Today: **partial**. The engine's seam 1 is a positional wrapper contract (B7). It has start (run the wrapper), wait (blocking subprocess with timeout), cancel (SIGTERM the process group, 60 s grace, `process.py:63`, return code 124 on timeout, `:17`). It has no poll and no detach: the engine blocks inside the allocation. That is fine for in-allocation DFT. The infra agent's trial jobs are separate allocations, so AI4S Studio needs its own submit/poll/cancel.

Smallest viable shape:

1. In-allocation (engine to AI4S Studio wrapper), keep what exists and fix the gaps:
   - Call: `bash <ai4s-wrapper> <work_dir> <pw_bin> <input> <nodes> <ranks_per_node> <threads_per_rank>`.
   - Env in: the existing `MATSIM_ASSIGNED_NODES`, `MATSIM_DEVICES_PER_NODE`, `MATSIM_DEVICE_MASK`, `MATSIM_NODE_DEVICES`, plus new `MATSIM_DFT_NPOOL` (engine passes through what AI4S Studio put in the plan; default: wrapper decides) and `MATSIM_DFT_TIMEOUT_SEC`.
   - Files that must exist after: `<work_dir>/pw.out` (stdout and stderr merged by the engine, `qe.py:154-165`) and, from AI4S Studio, `<work_dir>/launch.json` (nodes, ranks, npool, env actually used, start/end).
   - Exit code: the wrapper returns 0 when the process ran to "JOB DONE" (Lux's 134 mapped to 0 by the wrapper, `lux-qe-env.sh:43-56`), 2 for environment errors, 124 timeout, 137 OOM (from `sacct`/step state). It never judges convergence.
2. Out-of-allocation (infra agent to Slurm), AI4S Studio only: `ai4s-submit` (login node) wraps `sbatch --parsable -A "$ACCOUNT" ...` from a `launch-plan.json`, appends to the ledger before submitting (reserve) and after the job ends (consume, from `sacct`), polls `sacct -X -n --format=State,ExitCode,Elapsed,NodeList,MaxRSS -P` every 30 s, cancels with `scancel`. This mirrors the perf launcher's poll loop (`agents/launcher.md:174` on the perf branch). It is exempt from the in-allocation runner's "no sbatch" rule by design (B15).
3. Engine side of cancel: none needed beyond what exists.

Note `MATSIM_QE_LAUNCHER` is seam 2 (relaxation, `qe_relax.py:803-807`). Point it at the same AI4S Studio wrapper (it must accept both positional and placeholder forms, or the engine unifies the seams, B7).

### 4.4 Outcome and telemetry back to the infra agent

Today: **partial**. Signals AI4S Studio can obtain with no engine help, and the ones that need the engine:

| Signal | Source AI4S Studio can read itself | Evidence it works | Needs the engine? |
|---|---|---|---|
| Elapsed, state, exit code, nodes | `sacct -j J -X -P` | WALLOY run log (jobs 459533, 459729) | No |
| OOM and per-step memory | `sacct` `OUT_OF_MEMORY`, `MaxRSS`, step `oom_kill` event | job 459512: `oom_kill`, MaxRSS 28 GB | No |
| Live per-rank RSS | `sstat -j J.batch/stepid --format=MaxRSS` or `ps` via `srun --overlap` | not exercised; unverified | No |
| GPU utilisation, VRAM | `rocm-smi` through `srun --jobid=J --overlap -N1 -n1 [-w node]` | used for k4 (8 GPUs 7 to 99 percent); direct ssh not tried | No |
| Host CPU busy (the forces/stress tail) | `top` / `ps` via the same `srun --overlap` | gdb stacks and 100 percent CPU seen on job 459468 | No |
| Network | Omnistat NIC metrics, or `/sys/class/infiniband/*/ports/*/counters` on the node | **unverified** on Lux (the failing NIC was `bnxt_re0`, but counters were not read) | No (verify) |
| Parallel layout, k-points, FFT, estimated RAM | `pw.out` header | `K-points division npool = 8`, `Estimated max dynamical RAM per process > 55.24 GB` (k4 and k6) | No |
| Per-iteration time | `pw.out` `total cpu time spent up to now` lines | k4: about 30 to 45 s steady | No, but block-buffered (below) |
| Final timing table (`fft_scatter`, `mp_*`, `PWSCF WALL`) | end of `pw.out` | present when the run finishes or stops at `electron_maxstep` | No |
| SCF iterations, "converged" | `convergence has been achieved in N iterations` | k4: 42, k6: 41 | Engine owns "converged"; AI4S Studio may read N for scaling |
| Node-hours | `Elapsed x AllocNodes` | 5.5 node-h across 9 jobs | No |
| Scientific outcome per calc (converged, energy, forces, wall, scf_iterations_total) | engine `PWResult` (`qe_relax.py:596-630`) | exists in memory | **Yes**: write `<calc>/outcome.json` |

Caveat from the run: `pw.out` is block-buffered. k4 `pw.out` froze at atom 90 of 128 force lines for 37 minutes. A stalled file is not a hang: GPUs idle and ranks at 100 percent CPU means the host-side forces/stress tail (`OMP_NUM_THREADS=1`, BLIS `zgemm`). The infra agent must decide "hung" from CPU and GPU activity, not file growth.

Engine-side minimum: per calculation `outcome.json` `{calc_id, input_sha256, converged, scf_iterations, wall_time_sec, return_code, engine_commit}` (a serialisation of `PWResult`/`DFTResult`, `backends/dft/base.py`). AI4S Studio adds its own `launch.json` and measured resources to a run record (`tools/ai4s/records.py:53-80`, `slurm_job_ids`, `nodes`) so that the pair (workload, launch, measured) is one record per job.

### 4.5 LLM binding

Today: **partial** (B6, row 21, row 23).

- AI4S Studio owns: endpoints, model ids, token caps, keys, reachability (`sites/lux.yaml:73-111`), the role-to-binding map (`llm.default`, `llm.roles`, `llm.stages`, schema `campaign.schema.json:231-240`) and the infra agent's own binding.
- The engine consumes today: one endpoint per process from env (provider, URL, cap, key) and several named endpoints through the resources plan's `llm` pool: `MATSIM_LLM_ENDPOINTS` JSON (`backends/llm/servers.py:43`, `cli/resources.py:180-225`). Which role uses which server is decided in engine workflow code (`agents/interactive_chat.py:115-123` proposer and critics), not by a generic map.
- Smallest viable shape for several models and roles: (1) AI4S Studio always renders the `llm` pool of the resources plan with one named external server per binding (already done, `campaign_render.py:221-233`). (2) The engine accepts a role map whose values are those server names (the `agents:` section, section 5). (3) Until then, stage scripts pass `--llm-model/--llm-base-url` explicitly, per role where the engine CLI allows (`interactive` has `--critic-llm-*`, `cli/interactive.py:82-92`). (4) Keys stay as env names (`api_key_env`, `placement.py:84-93`); never in a file.

## 5. The `agents:` question

**Verdict: independent of the infrastructure agent; helpful, not required, for the boundary. It stays tabled, and lands after the infrastructure seams.**

Reasoning grounded in the code:

1. The engine's `planner/analyst/executor` are the roles of the objective graph (`agents/objective_graph.py:25-43`), a Plan, Execute, Analyze pipeline. They share one model for the whole graph state (`agents/state.py:83-85`; `planner.py:81-86` and `analyst.py:109-115` read the same three fields). The executor makes no LLM call (`roles/executor.py` has no `get_chat_model`). So an `agents:` map would today change at most two bindings, in one workflow.
2. The W-alloy application drives `workflow: full_supercell_campaign` (`examples/fusion_bcc_1024/application.yaml`), whose stages use no LLM (`campaign.yaml:155-157`); the E3 and AL paths call one chat model directly (`benchmarks/e3/run.py`, `active_learning/config.py:164-174` `LLMSeedConfig`). `ApplicationConfig` is `extra="forbid"` (`core/application.py:70`) with no LLM or agent field (`:67-90`), so the change is real engine surface.
3. The infrastructure agent is an AI4S Studio component. It does not run in the engine's graph, takes its binding from the site file (and the perf branch's own `llm.py`), and decides allocations, not science. It needs no `agents:` section.
4. What `agents:` would give the boundary: the engine stops deciding which model serves which discovery role (today: engine code and CLI flags), and AI4S Studio's `llm.roles`, now only recorded, becomes consumed.

Distinguish the two agent families explicitly in docs and schemas:

| | Discovery agents | Infrastructure agent |
|---|---|---|
| Where | engine (`agents/roles/*`, workflows) | AI4S Studio (`agents/infra/`, new) |
| Decides | which candidates, which hypotheses | nodes, ranks, npool, walltime, retries |
| LLM binding from | engine config (future `agents:`), AI4S Studio supplies endpoints | `sites/<site>.yaml` binding named by the site (new key `llm.infra_agent`) |
| Touches science | yes | never (probes only on `probe_allowed_keys`) |
| Submits jobs | engine dispatches inside an allocation | AI4S Studio, through the ledger |

Minimal engine seams the infra agent really needs, in the order to land them:

1. **Resources-plan injection** (`--resources` or `MATSIM_RESOURCES_PLAN`) so AI4S Studio's answer reaches engine-dispatched DFT (B10). S to M.
2. **Launcher seam**: npool and timeout passed through, wrapper exit-code semantics documented (4.3), one seam instead of two (B7). S to M.
3. **Workload descriptor and `probe_allowed_keys`** (4.1). S.
4. **Per-calculation `outcome.json`** (4.4). S.
5. **Solver profile / `extra_electrons` in `QEControls`** (B1). S. (Independent of the agent, but removes a writer from `pw.in`.)
6. **Submitter protocol** so the engine stops submitting on its own (B4). M to L.
7. **`agents:`** (last; independent). The PR must contain: an `agents:` mapping in `ApplicationConfig` (frozen, forbid-extra) whose keys are roles (`planner`, `analyst`, `proposer`, `critic`; `executor` is not an LLM role) and whose values are `{server: <llm-pool server name>, max_tokens?, temperature?}` plus role requirements (`structured_output`, `min_context`); resolution through the resources plan's `llm` pool names and `LLMServices.endpoint(name)` (`servers.py`), not model ids; validation that every referenced server exists; per-role entries replacing the single `llm_*` triple in `MatSimState`; fall-back to today's single-endpoint env behaviour when absent; tests for planner/analyst picking different servers; no keys in the file. Do not draft it further here.

## 6. Sketch of the infrastructure agent (AI4S Studio terms, not an implementation)

Name: `infra-agent` ("perf-agent++"), registered like `agents/perf-report` on the perf branch (`agent.yaml`, `playbook.md`, entry `ai4s.agents.infra:run`), running on a login node, never inside the workload allocation.

**Inputs.** (a) the workload descriptor (4.1) or a parse of `pw.in`; (b) the site file: node geometry (8 devices, 128 cores), partition limits (`batch`, 24 h, `runbook.md:70`), memory facts (B12: 24062M per CPU default, `--mem=0` on the step); (c) a budget from the campaign (`budget: {node_hours_total, node_hours_per_trial, max_nodes}`, new); (d) history: past run records.

**Trial ladder.** T0 static estimate (no job). T1: one node, a probe copy of the input with `electron_maxstep` 3 (the existing tool already supports `--set electron_maxstep=3 --copy-to probe`, `apply_scf_overrides.py:15-17`; edits limited to `probe_allowed_keys`), 15 to 30 minute cap. T2: two nodes, the same probe. T3 (only if T1 to T2 scale and the cap allows): the next size up. A real run then uses the winning shape. Each trial is labelled "not a result" and stored beside, never in, the calculation directory.

**Signals and where each is read** (all from 4.4): from T1/T2, wfcinit time (`pw.out` `total cpu time` before iteration 1), iteration-1 and iteration-2 time, QE's memory estimate, `sacct` MaxRSS per rank, `rocm-smi` GPU and VRAM use, host CPU busy, and QE's end-of-run timing table (communication share, `fft_scatter`, `mp_*`). Network utilisation: the QE timing table plus the 1-to-2-node efficiency; NIC counters only after they are verified (section 8, Q4).

**Decision rules**, each tied to something that happened in the W-alloy runs (`WALLOY-RUN-2026-12-04.md`):

| Rule | Evidence |
|---|---|
| npool: choose `npool = min(n_kpoints, total ranks)` and a divisor of the ranks; never default to the node count | npool 1 on 8 ranks: wfcinit 24 min and over 9 min for SCF iteration 1 with idle GPUs; npool 8: 2 min and about 30 s. The runbook's table assumed `npool = nodes` and predicted k6 at 6 to 10 node-h; measured 3.7 |
| Memory headroom: per rank need is a property of cell and cutoff, and does not shrink when nodes are added with `npool = ranks`; compute `ranks_per_node x est_rank_mem x ~1.0` (calibrated against MaxRSS at 128 atoms: 55.2 vs 57.8 GB, 93.3 vs 91.4 GB; the earlier 0.5 factor was wrong) against the node's usable memory; require `srun --mem=0`; after the run, check MaxRSS | k4 and k6 report the same QE estimate (55.24 GB per process) at 8 and 24 ranks; sampled RSS 23 to 28 GB per rank (the later sacct MaxRSS is 57.8 GB); step limit was 8 x 24 GB = 192 GB and ranks were OOM-killed (jobs 459512, 459521) until `srun --mem=0` |
| To cut per-rank memory: lower npool (split plane waves inside a pool) or fewer ranks per node, and accept the throughput cost; prefer adding nodes to a lower npool over leaving GPUs idle | `run-pw-gpu-lux.sh:16-18` (engine note: plane-wave split is slow without GPU-aware MPI); npool 1 pathology above |
| Scale up when SCF time per iteration falls near-linearly with nodes (efficiency over 0.7) and k-points per pool stays at or above about 4; scale down when GPU use is under about 40 percent and 1-to-2-node efficiency is under 0.7 | k4: 1 node, 36 k-points, 4.5 per pool; k6: 3 nodes, 112 k-points, 4.7 per pool; iteration time 30 to 44 s vs about 43 s |
| Separate the fixed tail from the scalable part before sizing walltime: forces/stress took about 37 min on the host and did not scale with nodes | k4 1 node 1 h 05; k6 3 nodes 1 h 13: three times the k-points on three times the nodes cost 8 minutes more |
| Treat tail time as an optimisation target, not a reason for nodes: try `OMP_NUM_THREADS` greater than 1 for that phase (open item), recorded as a lever like the perf-optimizer loop's `lever_catalog.yaml` | the 37 min tail |
| Walltime = 1.25 x (iterations x iteration time + wfcinit + tail), capped at the partition limit; refuse if the node-hour estimate exceeds the cap | k6 was moved from 2 to 3 nodes to fit the 2 h cap |
| Do not read buffered `pw.out` as liveness; use CPU and GPU activity | pw.out frozen 37 min at atom 90 of 128 |
| Failure classification: OOM, then fewer ranks per node or lower npool; UCX registration error (`ibv_reg_mr`) then the known env fix, not a scale change; TIMEOUT then one retry with a larger walltime inside the cap; `convergence NOT achieved` then stop, this is not infra (hand to engine or human) | jobs 459460/459464 (UCX), 459512/459521 (OOM) |

**Outputs.** (1) A run-level `launch-plan.json` (4.2), written freely within budget. (2) A proposed edit to `campaign.yaml` `resources.dft` (nodes_per_job, ranks_per_device, threads_per_rank, and the new `npool`, `walltime`) delivered as a diff for a human to merge, never auto-committed. (3) A one-page report with the evidence (job ids, MaxRSS, GPU use, timings) in the perf branch's `findings.json` and `perf_report.md` style.

**Safety.** Hard caps in the site and campaign (`max_nodes`, `node_hours_per_trial`, `node_hours_total`); every submission goes through the ledger (reserve before, consume from `sacct` after, release on cancel); `needs_approval` for any real run above a threshold (the 1,024-atom SCF stays gated); account only from the site allowlist and per-job parameter (`campaign_launch.sh:101-113`); one job at a time where the allocation says so; probe diffs must be a subset of `probe_allowed_keys` or the agent refuses; no change to any physics key, ever; every decision records its evidence.

**Reuse of the perf stack.** Orchestration pattern from the perf-analysis skill (launcher subagent writes a manifest, analysts and verifiers re-derive claims, synthesizer reports; verifiers may use at most one 1-node probe, `SKILL.md` subagent contract); user-mode Omnistat and VictoriaMetrics for GPU metrics (`omnistat.config.template`); FOM extraction (`foms.json`, `run_fom_extractor.py`) with new FOMs `scf_iter_s`, `wfcinit_s`, `tail_s`, `rank_rss_gb`, `node_hours`; the optimizer loop's lever catalogue and accept/revert rule for npool, threads and ranks; `tools/ai4s/records.py` for `result.json` and run records. What is new: the ledger, the submit tool, the probe transform with allow-list enforcement, a QE `pw.out` parser for timing and memory, and the decision rules.

## 7. Migration plan

### 7.1 Work plan, in order

| # | Item | Repo | Effort | Why now |
|---|---|---|---|---|
| 1 | Single launch plan: `resources.dft.{npool,walltime,mem}` in schema; render `launch-plan.json`; launcher passes it to wrappers; drop `#SBATCH -N/-p/-t` from job scripts (B5) | AI4S Studio | M | The agent's output needs one landing place |
| 2 | Site schema: `modules`, `launch.env`, `launch.srun_flags`, `memory`; move `lux-qe-env.sh` constants there; verify Lux geometry (B12, B10) | AI4S Studio | M | Memory cap becomes machine-readable |
| 3 | Move `deployments-lux/` to `sites/lux/`; one AI4S Studio wrapper implementing the engine wrapper contract (B7, B11) | AI4S Studio | M | One Lux launcher |
| 4 | Process health vs convergence split in `lux_pw_ok` / `check-pw-out.sh` (B8) | AI4S Studio | S | Removes the second parser |
| 5 | Engine PR A (small, together): solver profile or `extra_electrons` in `QEControls`; `probe_allowed_keys`; workload descriptor; `outcome.json`; read `MATSIM_LLM_MODEL` in `get_chat_model` (B1, B6, 4.1, 4.4) | engine (fork first) | S to M | Removes AI4S Studio from `pw.in` |
| 6 | Engine PR B: `--resources` / `MATSIM_RESOURCES_PLAN`; npool and timeout passthrough in the wrapper contract; unify the two QE seams (B10, B7) | engine | M | AI4S Studio's plan reaches engine-dispatched DFT |
| 7 | Stop shipping the config copies: generate them from the pin, then delete after PR A (B2, B1) | AI4S Studio | M | Pin describes what runs |
| 8 | Ledger and `ai4s-submit` (reserve, submit, poll, consume, cancel) with the allow-list probe tool (4.3) | AI4S Studio | M | Infra agent's actuator |
| 9 | `infra-agent` v0: static estimate plus T1/T2 ladder, report only, no auto-submit | AI4S Studio | M | First evidence on 128-atom runs we already have |
| 10 | Node-hour budget: engine accepts a cap from outside; infra ledger is authoritative (B9) | AI4S Studio + engine | S + S | One budget |
| 11 | Engine PR C: `Submitter` protocol; `slurm_jobs` becomes one implementation; engine configs lose account/qos/partition (B4) | engine | M to L | Single submitter |
| 12 | Move science drivers out of AI4S Studio into engine entry points (B3) | engine + AI4S Studio | L | Last: biggest, least urgent for the infra agent |
| 13 | `agents:` (section 5 list) | engine | M | Independent; after 5, 6 |
| 14 | One LLM binding system: perf-branch `llm.py` reads site bindings; add `llm.infra_agent` (B6, B15) | AI4S Studio | M | Infra agent's binding |

"Fork first" because upstream merges are slow: land PR A and B on `ashwinma/matsim-agents` and bump the pin to the fork commit, as the E3-QE work already does.

Status 2026-12-14: the fork-first path is done and closed. The sidecar and passthrough work (PR A, ORNL #167) and the `dft prepare` verb with the `--set` overlay (PR B, ORNL #168) were both merged into `ORNL/matsim-agents` on 2026-12-08, and the W-alloy campaign is pinned to ORNL main `052a62a` (the #168 merge), no longer to the interim fork commit `966ea41b`. The `AI4S_PREPARE_LEGACY=1` fallback in `prepare-walloy-lux.sh` is removed. Question 5 in section 9 is answered by the history above.

### 7.2 Validator rules (specified, not implemented)

All in `tools/ai4s_validate/`, run by `make check`. Start as warnings; promote to errors when the migration item that removes the existing hits lands.

| Rule code | Check | Existing hits today |
|---|---|---|
| `campaign-physics-value` (exists) | physics keys in `campaign.yaml`, `sites/*.yaml` | none |
| `boundary-physics-file` | any YAML under `campaigns/**` or `sites/**` containing a `PHYSICS_KEYS` key (extend the scan beyond `campaign.yaml`) | `application-lux.yaml [deleted 2026-12-08]`, `campaign-lux.yaml [deleted 2026-12-08]` |
| `boundary-scheduler-literal` | `#SBATCH -p/--partition`, `-q/--qos`, `-N/--nodes`, `-t/--time`, or `-A/--account` in tracked scripts under `campaigns/**` and `material_science/**/examples` (partition, QoS, nodes, time come from the launch plan; account is already covered by `SBATCH_ACCOUNT_LITERAL`) | `qe_kconv_job.sbatch:19-24`, `qe_1024_job.sbatch:13-20` |
| `boundary-account-literal-any` | the account allowlist values (`ven136`, `csc709`, `LRN110`) anywhere in `campaigns/**` outside `sites/` | `campaign-lux.yaml [deleted 2026-12-08]:106`, `campaign.yaml:184` (path) |
| `boundary-module-literal` | `module load`, `module use` outside `sites/**` and the site's own launcher dir | `lux-qe-env.sh:16-21` (until B12 moves it) |
| `boundary-site-path-literal` | `/lustre/`, `/ccs/`, `/autofs/` in a campaign file outside a `site` overlay or an `inputs.*.default` flagged `site_path: true` | `campaign.yaml:184` |
| `boundary-science-arg` | stage scripts passing science flags or keys: `--ecutwfc`, `--ecutrho`, `--kpts`, `--conv-thr`, `--set mixing*`, `--set electron_maxstep`, or writing `&SYSTEM`/`&ELECTRONS` keys | `prepare-walloy-lux.sh` (via `apply_scf_overrides.py`) |
| `boundary-engine-import` | `from matsim_agents` / `import matsim_agents` in `campaigns/**` stage scripts (use CLI verbs) | `prepare-walloy-lux.sh:48-53` |
| `boundary-science-driver` | Python in `material_science/models/matsim-agents/examples` setting known science constants (`fmax`, `maxiter`, `ROUNDS`) | `e3_mlip_lux_phosphorene.py`, `nb2o5_iterative_discovery.py` |
| `campaign-node-source` | a stage with `uses: [dft]` whose script contains a literal `-N`/`NODES` default while the campaign declares `resources.dft` | `submit-qe-kconv-lux.sh:13`, `submit-qe-1024-lux.sh:12` |
| `campaign-declared-config` | a stage script must not read a config path other than the one `engine.workflow_config`/`application` declares (or a generated file with a recorded hash) | `generate_inputs.sh` vs `campaign.yaml:146-147` |
| `boundary-llm-literal` | `127.0.0.1:<port>` or a fixed model name in tracked scripts; the endpoint must come from the rendered env | `run_e3_mlip_lux.sh:24,47` comments and defaults |

Not enforceable from here: anything inside the upstream engine pin (for example `#SBATCH` in `deployments/`). Mitigation: the policy in B11 plus a CI note listing the engine paths AI4S Studio never calls.

## 8. Open questions for the user

1. (Decided 2026-12-04: engine-side named profile, implemented.) Still open: confirm 150 for `electron_maxstep` is intended; the engine default is 200, so the profile is more restrictive.
2. May the infra agent submit probe jobs without a fresh human "yes" each time if every probe is under a fixed node-hour cap, or is every submission gated?
3. Where does the authoritative node-hour ledger live (a file under the shared project dir, or a Slurm-derived view)? The engine's `budget.py` is a separate file ledger today.
4. Is network utilisation required in v0? NIC counter availability on Lux (Omnistat or `/sys/class/infiniband`) has not been verified.
5. Should PR A and PR B go to the fork first (recommended) or straight upstream?
6. Do you want `agents:` kept tabled until items 5 and 6 are in, or pulled forward for the E3 multi-model comparison?
