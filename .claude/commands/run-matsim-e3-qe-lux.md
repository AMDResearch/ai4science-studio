# Run or continue the E3-QE/MACE active-learning campaign on OLCF Lux (matsim-agents)

> Generic flow (pin check, preflight, dry run, approval gate): `/run-campaign <name>`. This command is the E3-QE shortcut
> with the material-specific steps below; follow `/run-campaign` for the layered campaign mechanics.

Guide the user through preparing, dry-running and (only with explicit approval) launching the E3-QE/MACE
three-round active-learning pilot on Lux. Research/engineering use only. Default posture: read, check, dry-run.

## Step 0 - Cluster config and context

Check `.cluster-config.yaml` (repo root) or `~/.config/ai4science-studio/cluster.yaml`; if missing, run `/init-cluster`.
Then read, in order: `material_science/models/matsim-agents/recipes/e3-qe-lux/TAKEOVER.md` and
`KNOWLEDGE-BASE.md` (part 2 = open issues). Summarize to the user which pending items affect the requested task.

## Step 1 - Health checks (cheap, no compute)

1. **Lustre**: `timeout 60 ls <proj-shared>/ai4science/matsim-eval/` (one op). If it takes >30 s or times out, say so;
   Lustre was degraded (30-60 s/op; ven136 Lustre degraded again in 2026-12, so run directories default to `/lustre/orion/csc709/scratch/$USER/`). Never run recursive `find` on `/lustre/orion`.
2. **qe-gpu-bind** is a 22-byte no-op since 2026-11-20: bind GPUs yourself (`ROCR_VISIBLE_DEVICES` = local rank). The multi-rank
   slowdown was `OMP_PLACES`/`OMP_PROC_BIND` plus a UCC hang; see "Multi-rank launch" below. Do not "fix" the shared tree.
3. **Secrets**: confirm the LLM key of the active binding (`IGNITE_TOKEN` for the default muse-spark; see the launcher's `llm key:` line) is non-empty by printing only its length.
   Never echo, log or commit it.
4. **Pins**: `git ls-remote ashwinma-fork feature/e3-qe-lux-handoff` (use `timeout`); matsim-agents checkout is on that
   branch (base `feature/lux-qe-preset`).

## Step 2 - Questionnaire

- **Material** (phosphorene, nb_ta_o, zn_formate_mof, bcc_refractory, fcc_cantor, lifepo4). Warn that Cantor and LiFePO4
  labels are not force-qualified (KNOWLEDGE-BASE.md 1.1); the phosphorene pilot keeps the fixed 7x5x1 mesh
  (unconverged; workflow verification only, user decision 2026-12-02). Production phosphorene labels need the 0.07 1/A
  density mesh.
- **Account** (default `csc709`; `ven136` also allowed; a per-job parameter, `ACCOUNT=csc709`): pass on the command line (`sbatch -A`), never edit it into committed scripts.
- **Structures per round**: 64 (pilot). 5000 is tabled.
- **Scope**: dry-run only / health gate only / full pilot.

## Step 3 - Dry run first (always)

```bash
export MATSIM_E3_GPUS_PER_NODE=8
export MATSIM_E3_MLIP_STRUCTURES_PER_ROUND=64
source <matsim-agents>/examples/active_learning/env-lux/<material>.sh
python -m benchmarks.e3.qe_active_learning check --material <material> \
  --config examples/active_learning/e3_qe_mace_lux.yaml          # CPU-only
make check                                                        # Studio side (schema, docs, preflight --dry-run)
```
Report failures verbatim. Placement dry run: `dft` pool `max_concurrent` must be <= number of one-node job groups; the
container needs host `srun`/`scontrol` bound; `MACE_ARTIFACT_DIR` must contain `mace/maceomat0mediummodel`.

## Step 4 - Approval gates (stop and ask)

Do NOT proceed past a gate without an explicit "yes" from the user in this conversation:
1. Submitting any SLURM job (even the 17-second QE health gate).
2. Passing `--approve-compute` / starting a real AL run (consumes node-hours; pilot estimates in `PILOT-BUDGET.md`).
3. Resubmitting the phosphorene pilot after `ScientificCapacityError`: the one-time re-draw is spent; inspect the action
   catalog first and get a new decision.
4. Changing gates (energy 0.1 eV/atom, force MAE 0.02 eV/A), `n_select`, SCF settings or meshes.
5. Anything that contacts the QE owner or OLCF (user does that; offer the drafted questions).

## Step 5 - Launch conventions (after approval)

- Run on a Lux allocation: `sbatch -A <account> -p batch -N 8 --gpus-per-node=8 --exclusive -t 04:00:00`, driver inside
  the Apptainer ROCm image (`--rocm`, never `--nv`), host `srun`/`scontrol`/munge bound in. Or the `salloc` login-node
  pattern of `examples/run_e3_mlip_lux.sh` (do not sbatch that one).
- LLM: the site binding `muse-spark` (Ignite direct URL from `sites/lux.yaml`, `IGNITE_TOKEN`; the owner confirmed on 2026-12-15 that compute nodes reach it). The older login1 proxy (`http://login1:18181/v1` with `MATSIM_VLLM_API_KEY`) is only the `custom` binding now.
- QE: `export QE_SINGLE_RANK=1`; run the health gate first (one 4-atom phosphorene frame: `JOB DONE`, energy about
  -55.9747 Ry, zero `UCX ERROR`, ~17-23 s). If it fails, abort; do not spend the allocation.
- **Multi-rank launch** (validated 2026-12-04, `recipes/e3-qe-lux/QE-LAUNCH-FIX.md`): `OMP_NUM_THREADS=1`, leave `OMP_PLACES` and
  `OMP_PROC_BIND` unset, `OMPI_MCA_coll_ucc_enable=0`, `srun --mpi=pmix`, one GPU per rank. The E3 pilot wrapper still uses
  `QE_SINGLE_RANK=1` (8 independent 1-rank jobs per node is the fallback). Give any multi-rank test >=15 minutes before calling it hung.
- QE success = parse `pw.out` for `convergence has been achieved` AND `JOB DONE`; ignore exit code 134 (debug Open MPI).
- Log to a durable path, not scratch. Move (never delete) stale run dirs, only if they hold no completed labels.

## Step 6 - Monitoring and result reporting

Use `squeue`/the log; confirm the driver is alive before claiming it runs. After a run:
`python scripts/e3_qe_pilot_report.py <run_dir>...` (matsim-agents, branch `wip/qe-pilot-reporting` content) and report:
attempted vs successful labels, failure classes (SCF not converged, timeout, no output, parse failed), node-hours,
final total/absolute magnetization, protocol tag/U/conv_thr/k-mesh, the post-2026-11-20 QE caveat, the single-rank
caveat and the unconverged-mesh caveat. Label Cantor/LiFePO4 labels "insufficiently qualified". State that a
"not promoted" outcome at the 0.02 eV/A force-MAE gate is a result, not a workflow failure.

## Step 7 - Capture lessons

If you fix a script or find a new pattern, update `KNOWLEDGE-BASE.md` and
`.cursor/skills/ai4science-matsim-agents/reference/e3-qe-lux.md` in the same pass (see CLAUDE.md on lesson capture).

## Arguments

$ARGUMENTS
