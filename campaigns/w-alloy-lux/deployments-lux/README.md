# Lux (OLCF) deployment

OLCF Lux: AMD MI355X (gfx950), 8 GPUs and 128 CPUs per node, Slurm, plain Lmod (no Cray PE), Apptainer
ROCm images. This directory holds the Lux port of the W-alloy QE campaign
(`docs/workflows/w-alloy-first-test.md`, written for Frontier). Nothing here has been submitted yet.

Start with `material_science/models/matsim-agents/recipes/w-alloy-lux/runbook.md` (stage plan, node-hour estimates, per-stage checklists)
and `material_science/models/matsim-agents/recipes/w-alloy-lux/adaptation.md` (every Frontier-specific item and its Lux replacement).

| Path | Purpose |
| --- | --- |
| `setup/lux-qe-env.sh` | Sourced helper: module chain, `PW_BIN` resolution, `lux_srun_pw`, `lux_pw_ok` (output-based success test; `lux_converged` also cross-checks matsim-agents' `outcome.json` beside pw.out and only LOGS a `LUX-VERDICT-MISMATCH`, the grep verdict stands) and `lux_write_outcome` (runs `matsim-agents dft write-outcome` after the job; failure tolerated; `AI4S_WRITE_OUTCOME=0` / `AI4S_OUTCOME_CROSSCHECK=0` switch them off) |
| `setup/check-lux-readiness.sh` | Read-only login-node report: modules, pw.x, pseudopotentials, sinfo/sacctmgr, script rules |
| `setup/stage-pseudopotentials-lux.sh` | Login-node download of the pslibrary 1.0.0 PAW set into `MATSIM_PSEUDO_DIR` |
| `setup/build-openmc-lux.sh`, `setup/build-spectra-pka-lux.sh` | Delegators to the engine's Lux builders: SPECTRA-PKA (works) and OpenMC (the engine builder installs a serial HDF5, matsim-agents #117; `OPENMC_USE_DAGMC=1` adds DAGMC) |
| `setup/build-cad-dagmc-lux.sh` | Login-node conda build of the CAD-to-DAGMC environment for stage `demo_sector_transport` (needs internet) |
| `launchers/prepare-walloy-lux.sh` | Login-node input generation (`kconv` or `full`); calls `matsim-agents dft prepare kconv|campaign` on the engine's own campaign file with a site overlay (`--set`: campaign_id, Slurm metadata, `qe.conv_thr_ry`) and passes the campaign's engine SCF profile name (`AI4S_SCF_PROFILE`); `AI4S_PREPARE_LEGACY=1` restores the previous call |
| `launchers/submit-qe-kconv-lux.sh`, `launchers/submit-qe-1024-lux.sh` | Print (default) or submit (`SUBMIT=1`) the two jobs; account from `ACCOUNT=` (default `csc709`; `ven136` also allowed) |
| `launchers/check-pw-out.sh` | Pass/fail for any set of `pw.out` files, whole-file, ignoring the exit code |
| `campaigns/qe-1024/qe_kconv_job.sbatch`, `qe_1024_job.sbatch` | The job scripts (8 ranks per node, 1 OpenMP thread, GPU bound by `setup/lux-gpu-bind.sh`) |
| `campaigns/qe-1024/qe_segments.py`, `qe_segment_launch.sh` | QE checkpoint/restart driver for the 1,024-atom job (engine `qe_checkpoint`, policy `config/qe-checkpoint-lux.yaml`); each segment launches pw.x through `lux_srun_pw` (`qe_segment_launch.sh`) |

Rules kept (checked by `scripts/diagnostics/validate_deployments.py`, which is not run as part of preparation):
no `#SBATCH -A` (pass `-A` on the command line), no absolute `-o/-e` paths, no site project paths in files here.
Facility paths come from `PROJECT_ROOT`, `PW_BIN`, `MATSIM_PSEUDO_DIR`, `MATSIM_PY`.

Two Lux facts every script here depends on:

1. Lux's Open MPI 5.0.10 is a debug build: `pw.x` prints `JOB DONE.` and then exits 134. Success is read from
   the whole `pw.out` (`convergence has been achieved` and `JOB DONE`), never from the exit code or a file tail.
2. Launch settings for multi-rank `pw.x` (validated 2026-12-04, see `recipes/e3-qe-lux/KNOWLEDGE-BASE.md` 2.1): `OMP_NUM_THREADS=1`
   with `OMP_PLACES`/`OMP_PROC_BIND` unset, `OMPI_MCA_coll_ucc_enable=0`, `srun --mpi=pmix`, one GPU per rank via
   `setup/lux-gpu-bind.sh`. The shared `qe-gpu-bind` is a no-op since 2026-11-20 and is not used. `lux_srun_pw` applies all of this.

The AL driver and QE step wrapper used by E3-QE (`campaigns/w-alloy-lux/deployments-lux/launchers/_qe-step-lux.sh`) live on branch
`feature/lux-qe-preset`; this branch deliberately does not copy them. See the runbook for how the driver stage reuses them.
