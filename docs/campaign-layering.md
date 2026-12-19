# Cycle scientific output retention

## Alloy Hypothesis Search

The W-alloy campaign proposes 20 hypotheses per cycle over W, Ta, V, Cr, Ti, Hf
and Mo. Each composition may use any subset with at least two positive fractions;
no individual element is required. Fractions must be finite, nonnegative and sum
to one. Absent and explicitly zero elements are equivalent for duplicate checks.
Fusion-oriented W/Ta/V/Cr/Ti chemistry is prioritized in the proposal guidance;
Hf/Mo extensions are also allowed. Branch-specific training compositions are
projected onto the selected species, and geometry generation records realized
integer site counts. Concurrency remains capped at 10 branches and the temporary
54/128-atom exploration policy remains in force. Existing cycles are not rewritten.

## Ensemble Qualification And Refresh

Every campaign cycle launches its committee against that cycle's cumulative
training view and current promoted initializer (or the declared starting model).
An existing bootstrap directory is reusable only while its source training and
validation hashes and member count still match. Changed inputs require a fresh
round output directory; finished checkpoints are not silently retrained in place.

Production `uq calibrate`, `uq check` and `uq gate` verify distinct checkpoint
contents, distinct seeds, matching bootstrap/trained-data hashes, a common source
generation and initializer, and completed training histories. Each member must
improve its validation objective over its initializer. A committee whose every
member selects epoch 1 is blocked for training review, not forced to select worse
later epochs. Legacy models without this evidence must be retrained with the new
engine before qualification. This does not prove scientific accuracy: held-out
DFT calibration remains required, including representative defects and cell sizes.

Calibration retains timestamped per-structure evidence alongside its summary:
committee checkpoint hashes, geometry, ensemble force means, component standard
deviations, per-atom RMS spread, maximum and 95th-percentile local spread, and
primary-model DFT force errors. Nonfinite or negative scores/errors are rejected.
The deployed physics model remains member 0; reporting the ensemble mean does not
silently change the deployed potential.

The acquisition gate still uses global RMS component spread with population
standard deviation (`ddof=0`) and the fixed `0.02 eV/angstrom` threshold. Local
spread statistics expose size dilution but do not introduce an uncalibrated local
threshold. `below_threshold_policy: skip` means no DFT acquisition when all scores
are below threshold. Generic engine users may explicitly select `top_n` for the
previous fallback, within their existing selection/DFT budget; the campaign does
not enable it. Failed calibration is not evidence that low spread is trustworthy.
These changes require the updated engine and Studio together; the old engine pin
must be updated before production use.

## Diagnostic evidence, registries and late results

Cycle exports also retain persisted evaluation/training `.log` files, scheduler
`.out`/`.err` files and numerical arrays (`.npy`, `.npz`, `.h5`, `.hdf5`). An
allowlist admits agent state, jobs, reviews, events, resource/ledger records and
stage logs; environment dumps and arbitrary agent files are excluded. Secret-like
assignments are redacted from text, with original-source and sanitized-output
hashes recorded separately. Redaction is best-effort: never place credentials in
scientific logs. Source files are not modified.

Allowlisted records under the campaign-root `agents/` directory are also retained,
with `branch: null` so shared job/state evidence is not attributed to a hypothesis.

Model/checkpoint files inside the branch run (`.pk`, `.pt`, `.pth`, `.model`) and
allowlisted raw DFT attempt evidence are copied once into the run-level
`scientific-artifacts/sha256/<digest>` registry. Manifest records reference that
registry through `registry_path`; resolve it relative to the campaign run root,
not the snapshot directory. Hash-identical artifacts share one object. QE
wavefunctions, `.save` directories and restart scratch remain excluded. External
model paths are not automatically traversed: copy required external weights into
the run or preserve them separately with their recorded hashes.

New or changed files/scores create a numbered `scientific-output/supplement-XXXX`
snapshot without rewriting earlier bundles. Existing file/registry checksums are
verified before reuse. Call `freeze_cycle` again to capture late evidence; the
coordinator invokes it at cycle-completion gates. It does not continuously watch
already completed historical cycles.

The campaign-root `scientific-output-index.json` provides cross-round scalar
records with cycle, branch, snapshot, source, JSON pointer, evidence hash where
available, value and the containing result context. Units, references, thresholds,
uncertainties and assessability/convergence flags remain explicit in that context;
missing units are not guessed. Branch scores carry `scope=branch`, separate from
stage `evidence_record` rows. This is an evidence index, not a normalized table
asserting that unlike properties or model versions are comparable. CSV/JSONL
histories are retained in their native format; the scalar index traverses JSON.

When retrieving a file record, use `run_root / record["registry_path"]` if that
key exists; otherwise use `snapshot_directory / record["archive_path"]`. Verify
the resulting file against `sha256`. Keep the whole campaign root, including the
registry, for source-independent retrieval. Versioned manifests and registry data
are local retention, not an external backup policy.

Before opening the next scored hypothesis cycle, and before reporting the final
cycle complete, the coordinator freezes a portable bundle at:

```text
<run-root>/hypotheses/cycle-001/scientific-output/
  manifest.json
  branches/H00/<original relative scientific file paths>
```

The bundle copies persisted XYZ/extended XYZ, ASE trajectory, CIF and VASP
structure files, plus JSON/JSONL/CSV/YAML evidence files from every branch.
Numerical files are copied byte-for-byte; text evidence is secret-redacted as
described above. Allowlisted operational records and content-addressed model/DFT
artifacts are retained, while QE scratch remains excluded. Files are indexed by
branch, original relative path, archive or registry path, size and SHA-256.
Existing bundles are verified, never silently overwritten. A failed integrity
check prevents cycle advancement.

The manifest's `branch_screening_evidence` retains classification, damage and
realized-composition records, including missing/not-assessable values.
`structure_metric_links` records only explicit structure references found in
JSON result records, with the complete containing record and its JSON pointer.
This includes accepted and rejected results. Unresolved references are listed
in `unresolved_structure_references`; they must not be interpreted as verified
geometry-to-score links. Composition-level scores remain branch-level and are
not falsely assigned to every atomistic frame. Units and scientific caveats
remain in the original evidence files; no values or units are inferred.

```python
import hashlib
import json
from pathlib import Path

bundle = Path("run/hypotheses/cycle-001/scientific-output")
manifest = json.loads((bundle / "manifest.json").read_text())
for record in manifest["files"]:
  path = bundle / record["archive_path"]
  assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
links = manifest["structure_metric_links"]
branch_scores = manifest["branch_screening_evidence"]
```

This preserves existing scientific files, not structures that a stage never
wrote. Preserve model artifacts separately for reproducibility. The bundle is
local scientific output, not an off-site backup or proof that every stage has
produced every requested property. Review unresolved references and stage
scientific-readiness reports before claiming complete evidence.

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

See also: [`docs/architecture/studio-engine-boundary.md`](architecture/studio-engine-boundary.md) (ownership table, blurry spots, the contract for the infrastructure agent).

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
Current pins (first pin was `501f117`, 2026-12-03):

- `e3-mlip-lux`, `nb2o5-discovery`: `b09096cf98ca353cd41fad91d5df46834c86f76e` (upstream main, 2026-12-04; not re-run at it).
- `w-alloy-lux`: `5302744e8c5a879a9d399c7df9e7425a76f31e4d` (`ORNL/matsim-agents` main 2026-12-14, Max's pin: contains 052a62a (the merge of PR B #168 on top of PR A #167, both merged 2026-12-08) plus #171-#196; the previous pin was `052a62a0`. Sidecars and passthrough (`workload.json`, `outcome.json`, `MATSIM_DFT_NPOOL`/`MATSIM_DFT_TIMEOUT_SEC`/`MATSIM_MAX_NODE_HOURS`) and the `dft prepare` verb with the `--set` overlay. Its `src/` tree is identical to the interim fork pin `966ea41b`, which the Phase 4 validation used; generated `pw.in` are byte-identical to `d48ea6a5`). Before it the pin was the interim fork commit `966ea41bfa5bf6523cfad348391b7fd9f1975044` (`ashwinma/matsim-agents`, branch `feature/prepare-verb-and-overlay`, 2026-12-08). Before that the pin was `d48ea6a537765a624daec58fe8c83a4e21172b00` (`ORNL/matsim-agents` main after #166, 2026-12-07; it contains ORNL #159-#165 including the named QE SCF-solver profiles as #163; `electron_maxstep` is inherited from the engine default 200). Earlier the pin was `446a375b` (fork `ashwinma/matsim-agents`, branch `feature/scf-profile-on-ornl-main`: ORNL main `2995ab16` plus the same profile commits); `446a375b` is not an ancestor of `d48ea6a5` (ORNL squashed the profile commits into #163), and the files the profile touches are identical in the two trees.
  `w-alloy-lux` selects `hard-metal-conservative`, so it needs no Studio-side `pw.in` rewrite. This pin contains ORNL #159-#165 (second QE start, FM collapse detection and SCF-mixing fallback, materials classification, alloy elastic constants, competing-phase hull, transmutation timeline, production AL template); the W-alloy stages that call those features exist at the engine and are declared `blocked:` only for their missing inputs or qualified model.

### Bumping the pin

Never bump `engine.commit` together with another change. Check out the candidate in a matsim-agents checkout and run
`MATSIM_AGENTS_REPO=<checkout> MATSIM_PY=<python with its deps> tools/hpc/pin_bump_check.sh <new-40-char-sha> [--with-pytest]`.
It edits nothing: it re-runs, on a scratch copy of this tree with only `engine.commit` changed, the launcher goldens
(`tests/golden/launch`), the pin list (`tests/golden/pins`, which must also descend from upstream `b09096cf`, see
`tools/regress/pin_check.sh`), the generated W-alloy input goldens (`tests/golden/walloy-inputs`, `make regress-engine`) and the
consumer contract test (`tests/test_engine_contract.py`), prints every golden line that would change plus the `git diff --stat`
of the matsim-agents paths AI4Science Studio consumes, and exits 1 if any golden changed unless `--accept` is given. A pin bump
passes only when the printed differences are exactly the intended ones (the pin lines, and whatever matsim-agents change the bump is
for); then commit `engine.commit` and the updated goldens (`--update` of `golden_launch.sh`, `walloy_inputs_golden.sh`,
`pin_check.sh`) together, and run `tools/regress/no_inflight.sh` first if any job might be queued. The scratch copy changes only `engine.commit`: when a bump also changes `engine.repo` (as the return from the interim fork to
`ORNL/matsim-agents` did, 2026-12-14), the `repo=` column of `tests/golden/pins/pins.txt` is updated by `pin_check.sh --update`
after editing `campaign.yaml`, and the check will list the pin lines as changed. `MATSIM_PY` must import cleanly (any stderr
from the interpreter, such as a broken `distutils-precedence.pth` in a venv whose files a `/tmp` cleaner partly deleted, makes
the S5 step skip or fail); rebuild the venv from the matsim-agents `pyproject.toml` dependencies when in doubt. Today the three campaigns pin two
different commits (`tests/golden/pins/pins.txt`).

## SCF-solver profile (selected by name)

Solver-stability settings (`mixing_beta`, `mixing_ndim`, `electron_maxstep`) are neither AI4Science Studio config nor a
per-run physics override: the engine owns them as a NAMED profile (`matsim_agents.backends.dft.qe_scf_profiles`) and
writes the values into `pw.in` and the manifest. A campaign selects one with `engine.scf_profile: <name>`
(for example `hard-metal-conservative`, in engine main since PR #163; `w-alloy-lux` selects it). The launcher exports the name as `AI4S_SCF_PROFILE`; the Lux stages pass it
to the engine (`matsim-agents dft prepare kconv|campaign --scf-profile`).
Omitting the key keeps the engine default (byte-identical inputs). An unknown name fails in the engine, so the name must
exist at `engine.commit`. AI4Science Studio never edits a generated input; the validator still rejects any
`mixing_beta`/`mixing` key, because a profile is selected by name, not carried as a value.

## Node-hour cap (optional `node_hour_cap`)

`node_hour_cap: <number>` at campaign level (schema, next to `telemetry`; unset by default) is Studio's node-hour ceiling. `campaign_launch.sh` exports it as
`MATSIM_MAX_NODE_HOURS` (matsim-agents' `BudgetLedger` refuses to reserve or retry beyond it; the stricter of its own limit and this one applies) and as
`AI4S_NODE_HOUR_CAP` (the agent overview). Studio's value replaces an inherited one and a different inherited value is reported. Nothing outside matsim-agents'
ledger stops a running Slurm job at the cap.

**Two budget authorities (user-confirmed, merge of Max's branch 2026-12-14).** The campaign's `budget.max_node_hours` (a positive number; 50000 is the w-alloy-lux value, no longer a schema constant) and the signed `approvals/` plus the ledger of `campaign_agents reserve` (Max's) are one authority; `node_hour_cap` is the other. Both are active: `campaign_agents reserve` (used by `campaign_launch.sh` for sbatch stages and by `submit-qe-1024-lux.sh`) refuses a reservation that would take the node-hours reserved or consumed over all scopes past `AI4S_NODE_HOUR_CAP` (exit 6), whatever the approval would allow, and the approval refuses what the cap would allow; the stricter applies. `python -m campaign_agents` sets `AI4S_NODE_HOUR_CAP` from the campaign file, replacing an inherited value. Alternative: one authority only (drop either the cap check in `tools/campaign_agents/approvals.py` or `node_hour_cap` from the campaign). The jobs also export `MATSIM_DFT_NPOOL` (the pool count they launch with) for `dft write-outcome` only: the srun line keeps its explicit `-npool`.

## Accounts and keys

The Slurm account is a per-job parameter, never config: the site names the env
var (`scheduler.account.param: ACCOUNT`), an allowlist (`ven136`, `csc709`) and a
default (`csc709`); the launcher prints `sbatch -A "$ACCOUNT"` (with an `ACCOUNT=csc709`
prefix when the site default applies). The account is still never an `#SBATCH`
literal, and `make check` rejects a default outside the allowlist.
Why `csc709` is the default (user decision 2026-12-04): ven136 Lustre was degraded in
2026-12 (minutes per metadata operation) and csc709 is healthy; the default Lustre
paths follow (`/lustre/orion/csc709/scratch/$USER/...` for run directories,
`/lustre/orion/csc709/proj-shared/ashwinaji/ai4science/matsim-eval/...` for stable
data, including the pslibrary pseudopotentials that `MATSIM_PSEUDO_DIR` defaults to).
To switch back for one job: `ACCOUNT=ven136 tools/hpc/campaign_launch.sh ...`; the
shell value always wins over the default. The LLM key is the active binding's:
`IGNITE_TOKEN` for `muse-spark` and `ml4`, `AMSC_TOKEN` for the `claude-*-amazon` bindings, `MATSIM_VLLM_API_KEY` for `custom`; a file-backed key is
`<KEY ENV>_FILE` (`IGNITE_TOKEN_FILE`, `AMSC_TOKEN_FILE`; `MATSIM_VLLM_KEY_FILE` for `custom`). The launcher derives the names
(`AI4S_LLM_KEY_ENV`, `AI4S_LLM_KEY_FILE_ENV`) and prints only the variable name and the key length;
`tools/hpc/load_llm_key.sh` (sourced by the launcher on `--submit`) fills the key variable from the file variable.

## LLM bindings and what the engine supports

LLMs are hosted, not launched by Studio. `sites/lux.yaml` declares named
bindings (provider, model id, endpoint, token cap, key source): `muse-spark`
(Ignite direct URL, cap 32768, key `IGNITE_TOKEN`) and `ml4` (model id `le-chonk`,
Ignite direct URL, cap 4096, key `IGNITE_TOKEN`), and `claude-haiku-amazon` / `claude-opus-amazon` (AmSC Model Access Gateway, key `AMSC_TOKEN`).
The owner confirmed on 2026-12-15 that the Ignite direct URL is reachable from Lux compute nodes, so the login1 vLLM proxy
(`login1:18181` / `:18180`) is no longer the default path; it stays reachable through the `custom` binding. The campaign
maps `llm.default`, `llm.roles.<role>` and `llm.stages.<stage>` to binding
names.

Run-time selection: `llm.default` in the campaign is the declared default (muse-spark for the owner). Env `MATSIM_LLM_BINDING=<name>`
overrides it; the value must be a binding declared in the site overlay (otherwise the launcher exits 2 with the declared names), and
the launcher prints `ACTIVE LLM binding: <name> (source) host=<host:port> model=<id> cap=<n>` (never the key).

At commit b09096cf (unchanged from 501f117 for these items) the engine supports:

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

## Container image

`containers.image` (env `MATSIM_IMAGE_REF`, public `docker://rocm/pytorch:rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.12.0`,
~20 GB) and `containers.fallback_image` (7.2.2, used only if the preferred pull fails) name what to pull. `containers.sif`
(env `MATSIM_SIF`) defaults to `<cache>/pytorch_<tag>.sif`, where the cache is `AI4S_IMAGE_CACHE`, else
`$MATSIM_SITE_ROOT/images`, else `$HOME/.cache/ai4s/images` (home quota can be too small for 20 GB: point
`AI4S_IMAGE_CACHE` at project or scratch space). The launcher reports a missing SIF and prints the `apptainer pull`
command with `APPTAINER_CACHEDIR`/`APPTAINER_TMPDIR` under the cache; it never pulls. `/run-campaign` pulls on a login
node after asking. Overlays carry `needed_for` and are exported/checked only when a stage that would actually run
(DFT-gated stages excluded while DFT is off) uses one of those; the W-alloy campaign with DFT off needs no MACE overlay. An overlay may name a `backend` (MACE overlay: `mace`); it is also skipped when every matching stage declares a different stage-level `mlip_backend` (the W-alloy HydraGNN stages declare `hydragnn`).

## Stage scripts and modes

Stage fields: `script` (repo-relative, must be executable), `mode` (`login` runs the script on a login node, `sbatch` builds an
sbatch line, `wrapper` runs a script that prints or submits for itself; `SUBMIT=1` only with `--submit`), `blocked` (declared
blocker with date: the launcher exits 5 and prints it, after the DFT gate exit 4), `optional` (pre-step outside the chain).
Campaign `inputs` may carry an overridable `default` (e.g. the verified `MATSIM_PSEUDO_DIR`). Login-node stages use `MATSIM_PY`
(engine Python env) and need no container. W-alloy stage scripts live in `campaigns/w-alloy-lux/{stages,deployments-lux,config}`
and expect `MATSIM_AGENTS_REPO` (as `PROJECT_ROOT`) plus Studio's own `LUX_DIR`; generation runs under node-local `/tmp` and
writes a tarball because Lustre small-file latency stalls `prepare_campaign`.

## Using your own LLM

The `custom` binding in `sites/<site>.yaml` takes any OpenAI-compatible (vLLM) endpoint through model-agnostic env names; it has
no defaults for the URL and model, so selecting it without them fails with a clear message:

```bash
export MATSIM_LLM_BINDING=custom
export MATSIM_LLM_BASE_URL=<url>/v1
export MATSIM_LLM_MODEL=<model id>
export MATSIM_VLLM_KEY_FILE=<file holding the key>   # or MATSIM_VLLM_API_KEY; only its length is printed
# optional: MATSIM_LLM_MAX_TOKENS (default 8192)
```

Rendered engine env follows the active binding: `MATSIM_LLM_PROVIDER=vllm`, `MATSIM_LLM_MODEL`, `MATSIM_VLLM_BASE_URL`,
`MATSIM_VLLM_MAX_TOKENS`; the key stays in the binding's own variable (the loader also aliases it into `MATSIM_VLLM_API_KEY` for provider `vllm`, which the engine's single-endpoint env path reads) (`IGNITE_TOKEN`, `AMSC_TOKEN`, or `MATSIM_VLLM_API_KEY` for `custom`; a file named by `<KEY ENV>_FILE` is read by `tools/hpc/load_llm_key.sh`). Precedence for
engine-native variables: if you set `MATSIM_LLM_MODEL`, `MATSIM_VLLM_BASE_URL` or `MATSIM_VLLM_MAX_TOKENS` yourself, your value wins
over any binding (the launcher only exports a variable that is unset), and the rendered resources plan uses the same effective values.
The `/run-campaign` preflight one-token test uses this rendered env, not a fixed URL. `custom` is `verified: false`.

## Resources rendering

`resources:` in the campaign (`dft.{enabled,job_groups,nodes_per_job,max_concurrent}`,
`mlip.{gpus,max_concurrent,shares_nodes_with}`) plus the site `node_geometry`
renders to the engine plan (`resources: {launcher, geometry, pools}`, plus
`preview.nodes`) because upstream has no Lux preset. With `dft.enabled: false`
the `dft` pool is omitted and DFT-gated stages (`requires_flag:
resources.dft.enabled`) are refused by the launcher (exit 4). Allocation nodes:
`job_groups * nodes_per_job` when MLIP shares DFT nodes, plus one otherwise.
Pools that share a node are rendered with `share_with` on every overlapping pair (transitively). The W-alloy plans were checked with the engine at the pin (`matsim-agents resources validate`): DFT off fits 1 node; DFT on fits 8 nodes (`--nodes 8`, the launcher passes the allocation size). When `matsim-agents` is on PATH the launcher runs `matsim-agents resources
validate` on the rendered plan; otherwise that check is skipped and printed.

## Per-stage compute (`uses`)

Every stage declares `uses:` from `mlip` (GPU MLIP workers on the driver node),
`cpu-mlip`, `dft` (QE pool), `train` (training pool) and `llm`; `[]` means CPU, no-LLM work. `make check`
enforces: `mlip` needs `resources.mlip.gpus > 0` and a site MIOpen cache on
node-local `/tmp` (`containers.env.MIOPEN_USER_DB_PATH`, the e3-mlip-lux relax
slowdown fix); `dft` needs `requires_flag: resources.dft.enabled`; `llm` needs a
mapped binding; and with `dft.enabled` plus an MLIP pool,
`resources.mlip.shares_nodes_with` must be present (`[dft]` shares nodes, `[]`
keeps them separate). The MLIP pool is always one node, the driver's node (the
engine rejects a pool placed on a different node than the driver). MLIP worker
count env names (e.g. `MATSIM_E3_GPUS_PER_NODE`) go in `mlip.gpus_env`.

`resources.train` (`enabled`, `gpus`, `nodes`, `shares_nodes_with`) renders to the engine's
`training` pool (`nodes`, `devices`, `share_with`). At the pin the engine's AL loop
trains only when its own `al.yaml` sets `trainer.enabled: true` (default false;
that is science config and stays in the engine), and then requires a `training`
pool. The built-in HydraGNN fine-tuner runs as one local process (1 device, on
the driver's node) unless `trainer.train_launcher` is set; Studio does not render
that launcher. Checks: `uses: [train]` needs `train.enabled` with `gpus > 0`;
`shares_nodes_with` must be explicit (`[]` = dedicated node) when an mlip or dft
pool exists; mlip/train sharing must be declared on both sides (the engine
requires mutual `share_with`); on a node shared by mlip and train,
`mlip.gpus + train.gpus` must not exceed the site's GPUs per node (stricter than
the engine, which allows declared overlap).

W-alloy audit at the pinned commit (guide `docs/workflows/w-alloy-first-test.md`):

| Stage | Uses | Basis |
|---|---|---|
| `offline_checks` | none | validate/plan and synthetic mock tests, CPU |
| `generate_inputs` | none | structure build and QE input writing, CPU |
| `demo_sector_transport` | none | DAGMC OpenMC transport, CPU |
| `radiation_inputs` | none | SPECTRA-PKA is a 1-node no-GPU job; OpenMC has no GPU path |
| `higher_level_dry_runs` | none | dry runs submit nothing; an MLIP appears only if a cascade `PotentialSpec` selects backend `mlip` (not configured by the guide) |
| `defect_migration` | dft | QE pw.x/neb.x on GPUs; no MLIP in the guide path |
| `active_learning` | mlip, dft, llm, train | MLIP MD, DFT labels, fine-tune only if the engine `trainer.enabled` |

So no W-alloy stage at this pin is MLIP-only: the non-DFT runnable stages are
all CPU. MLIP-only GPU stages exist in `e3-mlip-lux` (`uses: [mlip, llm]`).
Unverified: whether defect generation or radiation chains will be configured
with an MLIP potential in a later pin (those need a new stage and a pin bump).

## Launch plan (consumed by the Lux submit wrappers)

`resources.dft` may carry optional `npool`, `walltime` and `mem` defaults, and an optional `workloads:` list (`n_atoms`, optional
`n_kpoints`, optional `nodes`/`npool`/`walltime`/`mem`/`threads_per_rank`) for a size ladder. `python -m ai4s_validate.campaign_render
<campaign.yaml> launch-plan [--out launch-plan.json]` renders one row per workload (plus a default row) with nodes, ranks, npool,
walltime, mem and omp; undeclared settings are `null`. `n_atoms`/`n_kpoints` are lookup keys only, never passed to matsim-agents. The
check `campaign-resources` rejects an `npool` that does not divide the rank count and duplicate workload keys. `launch-plan` is a separate subcommand, so the existing renders
are byte-identical; the plan also carries the site `partition`.

`submit-qe-kconv-lux.sh` and `submit-qe-1024-lux.sh` read the plan (`LAUNCH_PLAN=<json>`, which `campaign_launch.sh --submit` exports for
wrapper stages, or `AI4S_PYTHON` set so the wrapper renders it; both launchers are hand-run: the 128-atom k-point test and the 1,024-atom SCF are no longer campaign stages (2026-12-15, as in Max's tree), so the plan row is keyed by workload size, not by a stage; see `setup/lux-launch-plan.sh`). Precedence: explicit `NODES`/`WALLTIME`/`NPOOL`/
`PARTITION` > a matching WORKLOAD row (exact `n_atoms`+`n_kpoints`, else `n_atoms`; the default row never applies in the wrappers) > the wrapper literal (kconv
1 node 04:00:00; 1,024 atoms 8 nodes 12:00:00). The site partition becomes `-p` on the command line when a plan is read; the job scripts carry no
`#SBATCH -p/-N/-t` lines, so nodes, partition and walltime come only from the command line. `campaign_launch.sh` forwards `NODES`/`WALLTIME` to a wrapper
stage as follows: `NODES` only when the user set it (`--nodes` or an exported `NODES`; the campaign `allocation_nodes` is never forwarded, so the workloads row
(128 atoms x 4 k-points = 1 node) takes effect for a hand-run kconv); `WALLTIME` is `--time`, else an exported `WALLTIME`, else the campaign-derived stage
walltime, else the wrapper literal (04:00:00 for the hand-run kconv). Slurm logs go to `LOG_DIR` (default `OUTPUT_DIR/logs`, else `<run dir>/slurm-logs`), not the repo worktree.

**Size guard (user decision 2026-12-15, campaign owner's measurements, Max).** The fixed 1-node `-npool 8` shape (8 ranks per node) is validated
only up to 128 atoms. At 250 atoms the host runs out of memory (8 ranks per node, about 494 GB peak per rank); at 432 atoms a 32-bit record
overflows with 3 ranks per pool and pw.x stops in `open_buffer`. So both wrappers REFUSE (exit 7, message naming both limits) any cell above
128 atoms for which no validated `resources.dft.workloads` row (more than 1 node) exists, and any launch of such a cell on 1 node, even with an
explicit `NODES=1`; sizes between rows never inherit the 1-node shape. The cell size is `KCONV_N_ATOMS` / `CALC_N_ATOMS`, raised to the `nat` of
the prepared `pw.in` files. 54 and 128 atoms run unchanged; 1,024 atoms runs through its row (16 nodes, 4 pools) or the wrapper's own 16-node literal.
`lux_srun_pw` repeats the 1-node check from the job's `pw.in` for jobs submitted by hand, `campaign_render.lookup_workload` raises
`UnvalidatedShapeError`, and `make check` rejects a workloads row above 128 atoms with 1 node. The limit is `FIXED_SHAPE_MAX_ATOMS` (plan key
`fixed_shape_max_atoms`). To run another size: add a validated row, or use matsim-agents' size-aware layout (engine #194). NOT covered: the
active-learning pilots (`active_learning.pilots.per_tier` and `NODES` in `stages/active_learning_fanout.py` size the 250- and 432-atom tiers at
1 node; the engine launches pw.x there, and its size-aware layout `qe_layout` is not switched on in this branch).

## Site launch facts (declared copy)

A site overlay may declare `modules` (ordered, each `{env, default}`), `launch` (`ranks_per_node`, `max_omp_threads`, `cpu_bind`, `srun_flags`,
`env`, `unset`) and `memory.srun_mem`. `sites/lux.yaml` carries a COPY of what `campaigns/w-alloy-lux/deployments-lux/setup/lux-qe-env.sh`
loads and exports. `lux-qe-env.sh` reads them when `LUX_SITE_VALUES` points at a rendered file (`campaign_render <campaign.yaml> site-launch --out <file>`:
tab-separated records, so the compute node needs no Python); the submit wrappers render it next to the Slurm logs when `AI4S_PYTHON` is set
(`campaign_launch.sh --submit` sets it) and pass it with `--export`. Without it every value falls back to the literal in the script, which equals
the YAML: `tools/ai4s_validate/tests/test_site_launch_matches_script.py` (script literals vs YAML) and `test_site_values.py` (file vs literals) keep them honest.
Explicit variables (`ROCM_MODULE`..`QE_MODULE`, `RANKS_PER_NODE`, `OMP_*`, `SRUN_CPU_BIND`, `QE_UCX_GPU_DIRECT_RDMA`) still win over both.

## Running a campaign

`/run-campaign <name>` (Claude Code; Cursor skill `ai4science-matsim-agents`)
walks: read campaign and site, ask only for missing parameters, verify the pin,
preflight, dry-run non-DFT stages in order, then a hard approval gate before any
`--submit`. DFT-gated stages are reported as skipped while `dft.enabled` is false.

## Validation commands

```bash
make fix && make check          # includes schemas/campaign|site checks
make test                       # unit tests; `make test-fast` is a ~2 s subset
make regress                    # no-compute golden snapshots (launch, wrappers, pw.out verdicts, pins, boundary ratchet)
make regress-engine             # needs MATSIM_AGENTS_REPO + MATSIM_PY: generated W-alloy inputs + consumer contract
ACCOUNT=csc709 MATSIM_AGENTS_REPO=/path/to/matsim-agents \
  tools/hpc/campaign_launch.sh campaigns/w-alloy-lux/campaign.yaml --stage offline_checks
PYTHONPATH=tools python -m ai4s_validate.campaign_render campaigns/w-alloy-lux/campaign.yaml resources
```

Boundary rules (`tools/ai4s_validate/boundary.py`) report known hits as warnings against `tools/ai4s_validate/boundary_baseline.yaml`.
A NEW hit (or a baseline entry whose hit was removed) is also only a warning by default, so branches that add such a line stay
green; set `AI4S_BOUNDARY_STRICT=1` (or run `tools/regress/boundary_check.sh --strict`) to turn them into errors. Rules will be
promoted to errors step by step. After removing hits, shrink the baseline with `python -m ai4s_validate boundary-baseline`.

`check` errors: `campaign-pin`, `campaign-physics-value`,
`campaign-account-hardcoded`, `campaign-site`, `campaign-binding`,
`campaign-stage-id`, `campaign-script`, `campaign-resources`, `campaign-uses`.

## Agent hooks (stage and campaign `agents:`, inert)

Campaigns are declared in AI4Science Studio; monitoring, infrastructure and optimization agents attach to stages first, and matsim-agents
roles may attach later, individually or collectively. A stage may carry `agents:` and the campaign may carry a top-level `agents:` list
(declared agents; NOT the campaign_agents driver settings: admission, cycle_shared_stages, resubmit_states, max_resubmits, mlip_stage_job and
max_concurrent_per_task live in the top-level `execution_policy` object next to `allow_unqualified_mlip`; a campaign that still has `agents:` as a
mapping fails the check and `campaign_agents`, naming `execution_policy`; decided by the user, 2026-12-15); each entry is `{name, kind: monitor|infra|optimizer|science|helper, scope: stage|group|campaign, targets?, settings?, intent?, authority?, placement?}`. `scope: group` needs
`targets` (stage ids, a collective agent); a stage-level hook defaults to `stage`, a campaign-level one to `campaign`. The check
`campaign-agent` verifies that targets resolve and that scope matches where the hook is declared; `campaign-agent-settings` rejects physics
keys (the same list as everywhere else) inside `settings`. The hooks are inert: the launcher and the renders ignore them, and
`python -m ai4s_validate.campaign_render <campaign.yaml> agents` only lists them. No agent is implemented; the only shipped declarations are two
read-only monitors (w-alloy-lux: `dft-watch`, `node-hour-watch`). `optimize` (the original spelling) is still accepted and listed as `optimizer`. `intent` (one line), `authority`
(`read-only|may-submit|needs-approval`, descriptive) and `placement` (`login|lux_compute|lux_k8s`, default login) are optional; the read-only
agent overview ([agent-overview.md](agent-overview.md)) shows them next to live Slurm state.

## Future (tabled, not implemented)

An `agents:` section in the engine's ApplicationConfig (currently
`extra="forbid"`) mapping roles planner/analyst/executor to model bindings and
limits. Studio's `llm.roles` is shaped to feed it if the engine adds it.
