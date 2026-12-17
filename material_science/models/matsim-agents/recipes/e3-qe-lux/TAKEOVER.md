# E3-QE/MACE on OLCF Lux: handoff for Max Lupo Pasini and his coding agent

Research/engineering use only. Nothing here is a production scientific claim. Status date: 2026-12-02.
Read this file first, then [`KNOWLEDGE-BASE.md`](KNOWLEDGE-BASE.md) (what works / what is pending).
Agent entry points: Claude Code `/run-matsim-e3-qe-lux`; Cursor skill `ai4science-matsim-agents`.

## 1. Goal and protocol

Port Max's E3-QE/MACE protocol from Perlmutter to Lux: three-round active learning (AL) with
MACE-OMAT-0 (medium) as the MLIP, Quantum ESPRESSO (QE `pw.x`) as the DFT labeller, an LLM proposing
the acquisition hypothesis each round, six materials: phosphorene, Nb-Ta-O, Zn-formate MOF, BCC refractory,
FCC Cantor, LiFePO4. Pilot size agreed with Max (2026-11-17): **64 structures per round**
(`MATSIM_E3_MLIP_STRUCTURES_PER_ROUND=64`), `n_select` 16, 3 iterations, 48 labels per material
(`env-lux/PILOT-BUDGET.md`). Purpose of the pilot: verify the workflow end to end and record attempted vs
successful labels, qualification failures and cost. It is not a benchmark or production run.
The 5000-structure-per-round campaign is **tabled** until the 64-structure campaign is done.

Accuracy gates (Max, 2026-11-17, not to be relaxed): energy 0.1 eV/atom; force **MAE** 0.02 eV/A
(promotion gate). Labels that cannot meet numerical accuracy are flagged "insufficiently qualified", never
accepted by widening gates. Training trigger `E3_FORCE_ERROR_TOLERANCE` (0.2 eV/A) is separate and was not
addressed by Max.

State in one paragraph: all six materials have encoded QE settings, reference inputs and CPU-only `check`
passes. Labels for phosphorene, Nb-Ta-O, Zn-MOF, BCC qualify; LiFePO4 and FCC Cantor do not meet the force
gate. A 64-structure phosphorene pilot has not completed: it was stopped after two identical
`ScientificCapacityError` failures. Independently, multi-rank `pw.x` on Lux has been extremely slow since
~2026-11-20/23, so everything must currently run single-rank. Details and owners: KNOWLEDGE-BASE.md part 2.

## 2. Repository and branch map (pins)

| Repo | Role | Pin |
|---|---|---|
| `ai4science-studio` (this repo) | Launchpad / agent entry point: manifests, recipes, skills, docs | PR branch `feature/e3-qe-lux-handoff` (opened from the Studio worktree; base `main`) |
| `ORNL/matsim-agents` | Upstream engine (`python -m benchmarks.e3.qe_active_learning`) | Upstream PR target; see below |
| `ashwinma/matsim-agents` (fork, remote name `ashwinma-fork`) | Where the Lux work lives | **Integration branch `feature/e3-qe-lux-handoff`**, consolidated from the WIP branches below; base `feature/lux-qe-preset` |

Branches on the fork (heads verified with `git ls-remote ashwinma-fork` on 2026-12-02; re-verify before relying on
them). The integration branch below already merges all of the E3-QE wip branches:

| Branch | Content | Last recorded head |
|---|---|---|
| `feature/lux-qe-preset` | Lux QE preset, `_qe-step-lux.sh`, per-material `env-lux/*.sh`, `qe.py` JOB DONE check | 161ec01 (base of the integration branch) |
| `feature/e3-qe-lux-handoff` | **Pin this.** `feature/lux-qe-preset` plus every E3-QE wip branch below (except w-alloy), the newer pilot wrappers (health gate, guarded clean start, `QE_SINGLE_RANK`), account passed via `sbatch -A "$ACCOUNT"`, and `env-lux/HANDOFF.md` | 75e18ae (on `ashwinma-fork`) |


The pilot wrappers in `examples/active_learning/env-lux/pilot-launch/` on this branch are the source of truth: `wip/qe-pilot-phosphorene` on the fork does not contain the single-rank mode, health gate or guarded clean start, and the original Lustre pilot worktree (`matsim-eval/matsim-agents-pilot-phos`) still holds uncommitted copies of them (git there hangs; not verified clean).
| `wip/qe-reference-inputs` | Elemental references, 32-frame validation sets, `check-material.sh`; `check` reports configured structures_per_round (commit 4169d84 to cherry-pick) | d5faf36 |
| `wip/qe-kmesh-density` | `QEBackendConfig.kpoint_spacing_inv_A`, `env-lux/kdensity.sh`, `KDENSITY=1`, `KMESH-PHOSPHORENE.md` | 2c9c8f9 / f8c2919 (+ a6ce874/7500496 for the doc) |
| `wip/qe-label-qualification` | `scripts/e3_qe_label_qualification.py`, `e3_qe_ref_sweep.py`, `e3_qe_force_compare.py`, `LABEL-QUALIFICATION.md` | fdfc44c; round 2 5103bda |
| `wip/qe-convergence-tests` | `scripts/e3_qe_convergence.py`, `CONVERGENCE-TESTS.md`, `qe-gpu-bind-local.sh` | 5839197 (follow-ups blocked by the Lux multi-rank slowness) |
| `wip/qe-leakage-gpus` | Parent sidecars, `datasets/parent_leakage.py`, `MATSIM_E3_GPUS_PER_NODE` | 289561f (also carried as 262598c in the pilot branch) |
| `wip/qe-pilot-reporting` | `scripts/e3_qe_pilot_report.py`, magnetization parsing, `spin_configuration` | 35a662e |
| `wip/qe-pilot-phosphorene` | Pilot fixes: dft `max_concurrent` 8, scontrol bind, `MACE_ARTIFACT_DIR`, QE health gate, `QE_SINGLE_RANK` | d178ddd (head; includes the rebased leakage commit 262598c) |
| `wip/w-alloy-lux` | W-alloy campaign Lux prep (separate campaign) | 7fd8e44 |

Sources: memory notes `project_e3_qe_lux_*`, `walloy-prep/SUMMARY.md`. The consolidation agent's actual
commit list overrides this table; update it when the integration branch is final.

Shared data root of the 2026-11/12 runs (historical; ven136 Lustre degraded 2026-12; the stable default for new data is
`/lustre/orion/csc709/proj-shared/ashwinaji/ai4science/matsim-eval/`, scratch `/lustre/orion/csc709/scratch/$USER/`):
`/lustre/orion/ven136/proj-shared/ashwinaji/ai4science/matsim-eval/` containing `e3-qe-lux-inputs/`
(validation sets, elemental references, qualification and k-mesh raw output), `pilot-phos/` (wrapper scripts),
`lux-qe-regression/` (QE slowdown investigation), `images/` (ROCm SIF), `overlays/`.
Large artifacts are not in git.

## 3. How Studio launches matsim-agents on Lux

**Layering (2026-12-03).** New campaigns are declared in Studio as `campaigns/<name>/campaign.yaml` (engine
pinned by commit) on top of the reusable `sites/lux.yaml` overlay (account parameter, partition, containers,
hosted-LLM bindings), launched with `tools/hpc/campaign_launch.sh`; see `docs/campaign-layering.md`. Lux launchers
are to live in Studio, not in the engine fork. Until the E3-QE pilot wrappers are moved, the fork's
`env-lux/pilot-launch/` remains their source of truth (section 2).

Studio does not vendor matsim-agents. The model manifest
`material_science/models/matsim-agents/model.yaml` and recipes point at the upstream/fork checkout
(`MATSIM_AGENTS_REPO`), and Studio scripts (or the campaign runner `python -m ai4s run <campaign.yaml>`)
call into it.

**Login/compute split.** The LLM proxy accepts POST from login nodes and, as of 2026-11-19, also from compute
nodes at `http://login1:18181/v1` (verified in `pilot-phos/sbatch_pilot.sh` comment; the older recipe
`recipes/e3-mlip-lux` documents that compute nodes got 503 on POST via a loopback port-forward - the two are
not reconciled, treat the `login1:18181` direct POST as the current behaviour but re-test with a 1-token call).
Two supported patterns:
1. `salloc` + run the script on the login node; only `srun` stages go to compute (pattern of
   `examples/run_e3_mlip_lux.sh`; do not `sbatch` it).
2. `sbatch` driver on compute node 0 inside the Apptainer image, LLM by direct POST to `login1`
   (pattern of `pilot-phos/sbatch_pilot.sh`; 8 nodes x 8 GPUs, `--exclusive`, 4 h).

**Container.** Apptainer with `--rocm`, never `--nv`:
`images/pytorch_rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.12.0.sif` plus overlay
`overlays/mace-overlay.img` (read-only). Host `srun`, `scontrol`, `/usr/lib64/slurm`, `/run/munge` must be bound
into the container; without `scontrol` the allocation falls back to a placeholder node name `slurm-node-0`
and placement fails (see KNOWLEDGE-BASE.md). `ctr.sh` / `worker-python.sh` in `pilot-phos/` implement this.
Set MIOpen cache dirs to node-local `/tmp` (relax slowdown fix, `run_e3_mlip_lux.sh`).

**Accounts.** Pass the SLURM account on the command line (`sbatch -A <acct>` / `salloc -A <acct>`); do not
hard-code it in committed scripts (`make check` flags `#SBATCH --account=`). The account is a configurable
per-job parameter (user decision, 2026-12-02): `ven136` or `csc709`, whichever allocation the job should charge;
`csc709` is the default (user decision 2026-12-04, ven136 Lustre degraded)
(for example `ACCOUNT=csc709 sbatch -A "$ACCOUNT" ...`). Partition is `batch`. Note that `csc709` also appears as a
QE module-name suffix (`...-afar-23.2.1-csc709`, payload under the csc709 proj-shared area) for users who only have
csc709 access.

**LLM.** (Update 2026-12-15: the site default is now the Ignite direct URL with the key in `IGNITE_TOKEN` (`sites/lux.yaml`, binding `muse-spark`), which the owner confirmed is reachable from Lux compute nodes; the login1 proxy below is the older path, usable through the `custom` binding with `MATSIM_VLLM_API_KEY`.) Lux-hosted `muse-spark` via Ignite vLLM proxy (accepted by Max, 2026-11-16), 32768-token cap, Lux-only
objectives file:
```
MATSIM_VLLM_BASE_URL=http://login1:18181/v1
MATSIM_LLM_MODEL=muse-spark
MATSIM_VLLM_API_KEY      # source from a gitignored env file, e.g. $(cat "$HOME/.ignite_key"); never echo it
MATSIM_E3_OBJECTIVES_PATH=<matsim-agents>/benchmarks/e3/scientific-objectives-lux.yaml
```
Print only `${#MATSIM_VLLM_API_KEY}` to prove it is set. Note: `pilot-phos/sbatch_pilot.sh` currently carries the
key inline; move it to an env file before sharing that script.

**Frozen model cache.** `MACE_ARTIFACT_DIR` must point at the directory containing
`mace/maceomat0mediummodel` (sha256 `d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a`, from
`model.yaml`); the geometry subprocess raises `RuntimeError: MACE_ARTIFACT_DIR must identify the frozen
E3-MLIP model cache` otherwise (job 438259). Also set `MACE_CHECKPOINT`.

**GPUs.** `MATSIM_E3_GPUS_PER_NODE=8` (default is 4, an upstream Perlmutter constant). With 8, geometry uses
8 nodes x 8 GPUs = 64 workers; the check passes but a real launch across 8-GPU nodes was only exercised up to
the capacity error (not through full geometry to labels).

**Sbatch conventions.** Header: `-p batch -N 8 --gpus-per-node=8 --exclusive -t 04:00:00`, log to a durable
path (not scratch). Environment: source a per-material `env-lux/<material>.sh` (SSSP cutoffs, k-mesh, spin,
D3/U), then `QE_SINGLE_RANK=1` (see safety). Run the QE health gate first (one 4-atom phosphorene frame,
~17-23 s, energy -55.9747 Ry, `JOB DONE`, zero `UCX ERROR`); the pilot wrapper aborts with exit 3 otherwise.
This gate saved two 8-node allocations from burning.

## 4. Safety rules (hard)

1. **No real AL campaign or QE compute without the user's explicit approval.** `--approve-compute` is the
   code-level gate; never pass it on your own initiative. Dry-run (`check`, `--dry-run`, preflight) first.
2. **Never print, log, or commit secrets** (LLM key, AI4S relay bearer token, `.env` files). The relay token
   was once printed into an agent transcript and needs rotation (user action).
3. **QE success = parsed from `pw.out`**: both `convergence has been achieved` and `JOB DONE`. Open MPI 5.0.10
   on Lux is a debug build and exits 134 after `JOB DONE`; exit code is meaningless.
4. **Multi-rank pw.x launch recipe** (validated 2026-12-04, KNOWLEDGE-BASE.md 2.1): `OMP_NUM_THREADS=1`,
   `OMP_PLACES`/`OMP_PROC_BIND` unset, `OMPI_MCA_coll_ucc_enable=0`, `srun --mpi=pmix`, one GPU per rank (`ROCR_VISIBLE_DEVICES`
   = local rank). Not yet run with the E3 pilot wrapper (it still uses `QE_SINGLE_RANK=1`).
5. **`qe-gpu-bind` is a no-op** (22 bytes since 2026-11-20); do not rely on it for GPU binding.
6. **Do not contact the QE module owner (Quentarius Moore) or OLCF**; escalation is the user's job. Questions are
   drafted in `lux-qe-regression/QUENTARIUS-BUILD-ANALYSIS.md`.
7. Lustre is degraded (30-60 s per metadata op): no recursive `find` on `/lustre/orion`, use timeouts, read
   only specific files; prefer a local clone under node-local `/tmp` for git work.
8. Pilot labels (loose SCF, fixed meshes, FM starts) are pilot-only; do not present them as qualified
   references or ground-state claims. Flag, do not widen gates.
9. Never mix PBE and PBE+U labels in one matched accuracy assessment without explicit accounting.
10. Do not edit the shared QE tree (`proj-shared/qe`, `proj-shared/modulefiles`) or the frozen objectives file.

## 5. First steps for the next agent

1. Read KNOWLEDGE-BASE.md part 2; confirm with the user which pending items are still open.
2. Lustre health probe (one `ls` with `timeout 60`), `qe-gpu-bind` size, then the 17-second single-rank QE
   health gate (needs approval for the job).
3. Offline: `python -m benchmarks.e3.qe_active_learning check --material <m>` (CPU-only) for all six.
4. Inspect the phosphorene action catalog behind `phosphorene-small-reconstruction-black-phosphorene` before any
   resubmission (KNOWLEDGE-BASE.md 2.3). Ask the user: no further re-draw has been authorized.
5. Ask Max the open questions in KNOWLEDGE-BASE.md 2.9 before launching production-intent work.

## 6. Where things are documented

| Topic | File |
|---|---|
| Lux QE slowdown | `lux-qe-regression/{FINDINGS,UCX-DIAG,QUENTARIUS-BUILD-ANALYSIS}.md` |
| Approved pilot scope | `env-lux/PILOT-STATUS.md`, `env-lux/PILOT-BUDGET.md` |
| Reference inputs | `env-lux/REFERENCE-INPUTS.md` |
| Label qualification | `env-lux/LABEL-QUALIFICATION.md` |
| Cutoff/vacuum | `env-lux/CONVERGENCE-TESTS.md` |
| Phosphorene k-mesh | `env-lux/KMESH-PHOSPHORENE.md` |
| W-alloy Lux prep | `walloy-prep/SUMMARY.md` |
| Status table for Max | `../../STATUS-e3-lux-for-max.md` |
