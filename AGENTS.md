# Agent entry point (Cursor, Claude Code, Codex, and similar)

AI4Science Studio is an **agent-first** recipe collection. There is no application build for the science models themselves — the contract is YAML manifests plus scripts.

## Read first

1. Root [`models.yaml`](models.yaml) — **generated** index of every model. Do not edit by hand; change `<domain>/models/<slug>/model.yaml` and run `make fix`.
2. `<domain>/models/<slug>/model.yaml` — source of truth (HF id, license, recipes, env vars, hardware).
3. This file, then domain skills under `.cursor/skills/`.

## Layout

```
models.yaml
<domain>/models/<slug>/{model.yaml,README.md,recipes/,examples/}
```

Domains: `earth_science/`, `material_science/`, `protein_folding/`, `healthcare/`, `physics_simulation/`.

`protein_folding/` is an empty placeholder until a model is added — keep the domain.

## Validation (run this after any manifest or examples/ change)

```bash
make check        # schema, index, scripts (bash -n + shellcheck errors), docs, preflight --dry-run
make check-fast   # schema + index only (pre-commit)
make fix          # regenerate models.yaml from */models/*/model.yaml
```

`make check` does **not** pull container images. It only checks that `container_image` looks like `name:tag` or `*.sif`. Install `shellcheck` for local error-severity lint (CI installs it).

Validators live in `tools/ai4s_validate/` and return structured findings (importable). Future agent evals under `evals/` should grade by calling the same library, not by scraping logs.

## Adding a model

1. Copy `_template/` to `<domain>/models/<slug>/`.
2. Fill `README.md` and `model.yaml` (include a short `summary` for the generated index).
3. Add recipes and `examples/` scripts (`docker_run.sh`, `run_*`, `preflight_*.py` with `--dry-run`, `sbatch_*_amd.sh`).
4. Run `make fix && make check`.
5. Do not commit checkpoints, datasets, or secrets.

## Conventions

- Hugging Face id `org/model` → directory `org__model`, unless a public name is documented in the model README.
- **No site-specific paths, partitions, node lists, or job IDs** in committed `examples/` or `recipes/`. `make check` flags `/shared/<user>`, `/home/<user>`, `#SBATCH --partition=` that is not `YOUR_*`, and strings that look like recorded SLURM job ids. Site values belong in gitignored `.cluster-config.yaml`.
- Healthcare content is research/engineering only — no PHI, no clinical claims.
- Capture lessons in `.cursor/skills/` (`SKILL.md` for triggers, `reference/` for long HPC notes) and a rule if the mistake is procedural.

## Skills and commands

- Cursor: `.cursor/skills/` — keep `SKILL.md` short; load `reference/` when debugging HPC or a specific model.
- Claude Code: `.claude/commands/` plus [`CLAUDE.md`](CLAUDE.md) (pointer to this file)
- Campaigns (pinned engine + site overlay): `/run-campaign <name>`, design in `docs/campaign-layering.md`, `campaigns/*/campaign.yaml`, `sites/*.yaml`; AI4Science Studio vs engine ownership: `docs/architecture/studio-engine-boundary.md`
- matsim-agents E3-QE on Lux: `/run-matsim-e3-qe-lux`, skill `ai4science-matsim-agents`, docs in `material_science/models/matsim-agents/recipes/e3-qe-lux/` (start with `TAKEOVER.md`)

## Shared checkouts and running campaigns (agent sessions)

Several agent sessions (Copilot, Claude Code) work in this tree and its worktrees at once.

- Before editing a file in a shared checkout, run `tools/hpc/session_claim.sh check <path>`; if it is claimed, do
  not edit it. Claim what you edit: `session_claim.sh claim <your-session-id> <path> --hours 4`, release when done.
- Never edit, check out or reset a worktree claimed by `driver-*`: a campaign driver runs from it.
- Work on a new branch in its own worktree (`git worktree add`), push to the PR branch, then fast-forward shared
  checkouts. Never leave uncommitted edits in a shared checkout.
- Claims are files under `$SESSION_CLAIMS_DIR`, default `<git-common-dir>/session-claims` (shared by every worktree of one clone, never
  committed); set `SESSION_CLAIMS_DIR` to one directory to share claims across clones.
- Stop a running campaign with `touch <run-root>/STOP` (no new submissions; pilots finish their shard), never by
  killing jobs one by one. All its Slurm jobs are named `walloy-<campaign-id>-*`.
