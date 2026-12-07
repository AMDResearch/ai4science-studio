# Lux (OLCF) deployment

OLCF Lux: AMD MI355X (gfx950), 8 GPUs and 128 CPUs per node, Slurm, plain Lmod (no Cray PE), Apptainer
ROCm images. This directory holds the Lux port of the W-alloy QE campaign
(`docs/workflows/w-alloy-first-test.md`, written for Frontier). Nothing here has been submitted yet.

Start with `material_science/models/matsim-agents/recipes/w-alloy-lux/runbook.md` (stage plan, node-hour estimates, per-stage checklists)
and `material_science/models/matsim-agents/recipes/w-alloy-lux/adaptation.md` (every Frontier-specific item and its Lux replacement).

| Path | Purpose |
| --- | --- |
| `setup/lux-qe-env.sh` | Sourced helper: locates the matsim-agents Lux QE launcher, `PW_BIN` resolution, `lux_srun_pw`, `lux_pw_ok` (output-based success test) |
| `setup/check-lux-readiness.sh` | Read-only login-node report: QE launcher, pw.x, pseudopotentials, sinfo/sacctmgr, script rules |
| `setup/stage-pseudopotentials-lux.sh` | Login-node download of the pslibrary 1.0.0 PAW set into `MATSIM_PSEUDO_DIR` |
| `setup/build-openmc-lux.sh`, `setup/build-spectra-pka-lux.sh` | Login-node builds for the radiation stage (toolchain given by env, not guessed) |
| `setup/build-cad-dagmc-lux.sh` | Login-node conda build of the CAD-to-DAGMC environment for stage `demo_sector_transport` (needs internet; the DAGMC OpenMC is `OPENMC_USE_DAGMC=1` with `build-openmc-lux.sh`) |
| `launchers/prepare-walloy-lux.sh` | Login-node input generation (`full`); the SCF solver comes from the engine profile in `campaign.yaml` (override script only without one) |
| `launchers/submit-qe-1024-lux.sh` | Print (default) or submit (`SUBMIT=1`) the 1,024-atom SCF job; account from `ACCOUNT=` |
| `launchers/check-pw-out.sh` | Pass/fail for any set of `pw.out` files, whole-file, ignoring the exit code |
| `campaigns/qe-1024/qe_1024_job.sbatch` | The job script (one MPI rank per GPU, 8 per node, k-point pools, via the matsim-agents Lux QE launcher) |
| `campaigns/qe-1024/apply_scf_overrides.py` | Fallback only (no `engine.scf_profile`): adds `mixing_ndim`, `electron_maxstep` and `mixing_beta` to generated inputs, with a hash record |

Rules kept (checked by `scripts/diagnostics/validate_deployments.py`, which is not run as part of preparation):
no `#SBATCH -A` (pass `-A` on the command line), no absolute `-o/-e` paths, no site project paths in files here.
Facility paths come from `PROJECT_ROOT`, `PW_BIN`, `MATSIM_PSEUDO_DIR`, `MATSIM_PY`.

Two Lux facts every script here depends on:

1. The old Lux Open MPI debug build exited 134 after `JOB DONE.`; the new matsim-agents QE stack has exited 0 in every validated job (#107-#115), but 134 is still tolerated. Success is read from
   the whole `pw.out` (`convergence has been achieved` and `JOB DONE`), never from the exit code or a file tail.
2. QE runs through the matsim-agents Lux QE GPU stack (`deployments/lux/launchers/run-pw-gpu-lux.sh` in the engine
   checkout at the pin, built by `deployments/lux/setup/build-qe-gpu-lux.sh`; guide: `docs/quantum-espresso-lux.md`). It owns the
   module chain and GPU placement (one rank per GPU, `--gpus-per-task=1`). Spread work with k-point pools (`-nk`), not across
   ranks of one pool. This replaces the earlier `qe/develop_omp5_76omp-lux-tuned` module and `qe-gpu-bind` wrapper.

The AL driver and QE step wrapper used by E3-QE (`campaigns/w-alloy-lux/deployments-lux/launchers/_qe-step-lux.sh`) live on branch
`feature/lux-qe-preset`; this branch deliberately does not copy them. See the runbook for how the driver stage reuses them.
