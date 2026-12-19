# Run a Studio campaign declaration on its site (generic)

Walk the user through a layered campaign (`campaigns/<name>/campaign.yaml` + `sites/<site>.yaml`): pin check, preflight,
dry run, and (only with explicit approval) submission. Research/engineering use only. Default posture: read, check, dry-run.
Design: `docs/campaign-layering.md`.

## Step 0 - Read the declaration

Campaign name = `$ARGUMENTS` (first word). Read `campaigns/<name>/campaign.yaml` and the `sites/<site>.yaml` it names.
Summarize: engine pin, stages (id, `uses`, gated by `resources.dft.enabled`, script or TODO), `resources`, LLM bindings.
For E3-QE also read `material_science/models/matsim-agents/recipes/e3-qe-lux/TAKEOVER.md`.

## Step 1 - Ask only for what is missing

Check the environment first; ask only about unset items: `ACCOUNT` (default `csc709`; `ven136` also allowed; per-job, from the site allowlist),
`MATSIM_AGENTS_REPO` (checkout), the LLM binding (`MATSIM_LLM_BINDING`, with its endpoint env for `custom`), the campaign `inputs` (e.g. `MATSIM_PSEUDO_DIR`, default the csc709 proj-shared pslibrary copy), `MATSIM_SIF` (or `MATSIM_SITE_ROOT`), and
the LLM key of the ACTIVE binding (`IGNITE_TOKEN` for muse-spark / ml4, `AMSC_TOKEN` for claude-*-amazon, `MATSIM_VLLM_API_KEY` for `custom`; or the `<KEY ENV>_FILE` file variable; the launcher prints which one it expects). Never ask for or print a key value.

## Step 2 - Pin and preflight (no compute)

1. Pin: `ACCOUNT=<acct> MATSIM_AGENTS_REPO=<repo> tools/hpc/campaign_launch.sh campaigns/<name>/campaign.yaml` (dry run).
   Exit 3 = pin mismatch or dirty engine checkout: report both shas and stop; do not edit the pin without the user.
2. Lustre latency: `timeout 60 ls <shared data root>` once; >30 s means degraded (no recursive `find` on Lustre).
3. LLM endpoint, only if a stage uses `llm`: the ACTIVE binding is `llm.default` unless `MATSIM_LLM_BINDING` selects another
   (`muse-spark`, `ml4`, `claude-haiku-amazon`, `claude-opus-amazon`, or `custom` for your own endpoint; `custom` needs `MATSIM_LLM_BASE_URL`, `MATSIM_LLM_MODEL`). The launcher
   summary prints `ACTIVE LLM binding: <name> host=... model=...`. Never hardcode a URL: render the env and use it, e.g.
   ```bash
   eval "$(PYTHONPATH=tools python -m ai4s_validate.campaign_render campaigns/<name>/campaign.yaml env)"
   # key: the variable named by the launcher's `llm key:` line (e.g. $IGNITE_TOKEN), or read the file named by its <KEY ENV>_FILE variable; print only its length
   # (muse-spark and ml4 are on the Ignite direct URL, reachable from compute nodes per the owner, 2026-12-15; the login1 proxy is no longer the default)
   # The header goes in on stdin (-H @-), so the key never appears in curl's argv / process listings.
   printf 'Authorization: Bearer %s\n' "$KEY" | \
   curl -sS -m 60 "$MATSIM_VLLM_BASE_URL/chat/completions" -H @- -H 'Content-Type: application/json' \
     -d "{\"model\":\"$MATSIM_LLM_MODEL\",\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" -o /dev/null -w '%{http_code}\n'
   ```
   Report status and key LENGTH only. A binding with `verified: false` has unconfirmed compute-node reachability; say so. If the user
   has no muse-spark, ask for the endpoint, model id and key file and have them `export MATSIM_LLM_BINDING=custom ...`.
4. `make fix && make check` (and `make test` if tools changed). Report failures verbatim.
5. If the `matsim-agents` CLI is available: `matsim-agents resources validate <rendered plan>` (launcher prints it).

## Step 2b - If the SIF is missing

The launcher reports `SIF MISSING: <path>` and prints the exact pull command (dry runs never pull). Check the path
(`MATSIM_SIF`, else the per-user cache under `AI4S_IMAGE_CACHE` / `MATSIM_SITE_ROOT` / `$HOME/.cache/ai4s/images`).
If absent, **ask the user**, then on a LOGIN node (never a compute node) run the printed command, e.g.
```bash
APPTAINER_CACHEDIR=<cache>/.apptainer-cache APPTAINER_TMPDIR=<cache>/.tmp \
  apptainer pull <sif> docker://rocm/pytorch:rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.12.0
```
Warn: ~20 GB and many minutes; if `$HOME` quota is small, set `AI4S_IMAGE_CACHE` to project/scratch first. Use the
fallback `rocm7.2.2_..._release_2.10.0` image (sites file `containers.fallback_image`) ONLY if the preferred pull fails,
and tell the user. Then `export MATSIM_SIF=<path>` and re-run the dry run. A missing MACE overlay matters only when an
active stage uses `mlip`/`cpu-mlip` (W-alloy with DFT off does not need it).

For torch-needing stages (`properties run`, active learning) use the opt-in container mode: after the pull, build the
matsim-agents overlay with `material_science/models/matsim-agents/recipes/w-alloy-lux/build-torch-overlay.sh`, then export
`MATSIM_CONTAINER=1`, `MATSIM_SIF`, `MATSIM_CONTAINER_OVERLAY` (see `torch-container.md`; paths are env vars, never hardcoded).

## Step 3 - Dry run stages in order

For each stage in declared order, run `tools/hpc/campaign_launch.sh ... --stage <id>` (dry run) and record a status:
- **ran** (dry run completed / script executed with approval),
- **blocked (why)**: script is a declared TODO, missing input, pin/preflight failure, upstream stage blocked,
- **skipped (DFT)**: `requires_flag: resources.dft.enabled` while `dft.enabled` is false (launcher exit 4).
Stages with `uses: [mlip]` need GPUs on the driver node with the MIOpen cache on node-local `/tmp` (site env does this).
Stop at the first blocked stage whose `required_for_next` matters.

## Step 4 - Approval gate (stop and ask)

No `--submit`, `sbatch`, `salloc` or engine dispatch (`--approve-compute`, `dispatch=True`) without an explicit "yes" in
this conversation, naming the stage, account, nodes and walltime. Stages with `needs_approval: true` need a fresh yes.
Changing `dft.enabled`, pool sizes, the pin or any physics value is a decision for the user (physics lives in the engine).

## Step 5 - Report

Table per stage: `ran` / `blocked (why)` / `skipped (DFT)`, plus pin sha, account, key length, preflight results, and what
is unverified. Capture lessons per CLAUDE.md (skill reference, KNOWLEDGE-BASE) in the same pass.

## Arguments

$ARGUMENTS
