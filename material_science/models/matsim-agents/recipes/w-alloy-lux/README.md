# W-alloy campaign on Lux (top priority; keynote showcase)

**Status 2026-12-04: offline stages re-run at engine b09096cf (CPU only, no Slurm, no pw.x), same results as at 501f117. DFT is switched ON in the campaign (user decision), still dry-run by default; the Lux QE launch recipe is validated on a small phosphorene case, the 128-atom W-alloy test is still pending, so no W-alloy DFT result exists yet.** Research and engineering use only.

Declared in Studio as `campaigns/w-alloy-lux/campaign.yaml`: engine `ORNL/matsim-agents` pinned to upstream main
`b09096cf98ca353cd41fad91d5df46834c86f76e` (PR #83 is already merged; no `w-alloy-campaing` branch needed), site overlay
`sites/lux.yaml`, DFT stages gated by `resources.dft.enabled` (now `true`; the 1,024-atom SCF, defect/NEB and active-learning stages keep `needs_approval`). See `docs/campaign-layering.md`.
Dry run: `/run-campaign w-alloy-lux` or `tools/hpc/campaign_launch.sh campaigns/w-alloy-lux/campaign.yaml --stage <id>`.
Lux launchers live in Studio: `campaigns/w-alloy-lux/{stages,deployments-lux,config}`; `runbook.md` (stage plan, node-hour
lower bounds) and `adaptation.md` (24 Frontier-specific items and their Lux replacements) sit next to this file.

Upstream reference: `docs/workflows/w-alloy-first-test.md` at the pinned commit. Target: BCC W640Ta128Cr64V96Hf32Mo64,
8x8x8 cells, 1,024 sites, a = 3.16 A, ten pslibrary 1.0.0 PBE PAW UPFs (W Ta Cr V Hf Mo Re Os H He). The 100K-agent demonstration
is a north star, not a current requirement; the focus is correctness of the campaign.

## Engine protocol at the pin (provisional, not converged)

Cutoffs 100/1200 Ry, degauss 0.010 (mv), conv_thr 1e-9 (was 1e-7 in the 2026-12-04 runs; Max, 2026-12-06), mixing_beta 0.2, k 3x3x3 (derived from k-spacing 0.10 2pi/A). A magnetism
block (Cr, starting 0.1) prepares every structure nonmagnetic, ferromagnetic and antiferromagnetic: **18 prepared entries
(15 SCF + 3 NEB), none `INPUT_BLOCKED`**. Directories are state-qualified (`vacancy_nonmagnetic`, ...). Minimum pseudopotential
cutoffs (53.793/645.077 Ry) are enforced in code. No converged 1,024-atom QE result exists. The former 51/650 Ry, 2x2x2 and nine-entry
guide are obsolete. Physics lives in the engine; AI4Science Studio never overrides it. The Lux SCF-solver settings (mixing_beta 0.1, mixing_ndim 12,
electron_maxstep 200, inherited from the matsim-agents default since pin 446a375b; earlier k4/k6/k8, cutoff and vacancy runs used 150 with conv_thr 1e-7 and never reached the limit, 42 iterations) are an engine-owned named profile, `hard-metal-conservative`, selected by `engine.scf_profile` in `campaign.yaml`;
nothing rewrites a generated `pw.in`.

## Status and results of offline checks

| Stage (campaign id) | Status | Evidence |
|---|---|---|
| `stage_pseudopotentials` (optional) | ran | 10/10 UPFs sha256-match the engine manifest; copy at the `MATSIM_PSEUDO_DIR` default in `campaign.yaml` (move to a stable project path before compute) |
| `offline_checks` | ran, pass (re-run at b09096cf, 2026-12-04) | `validate` exit 0 (1,024 sites, repeats 8,8,8), `plan` exit 0, pytest subset 37 passed |
| `generate_inputs` | ran, pass (re-run at b09096cf: structures byte-identical, pw.in identical apart from the path and the three Lux solver keys) | 18 entries PREPARED, pw.in sanity (nat, 100/1200 Ry, K_POINTS 3 3 3, UPFs present); 128-atom k4/k6/k8 inputs also prepared |
| `radiation_inputs` | **blocked** (partly) | 2026-12-04: SPECTRA-PKA builds on Lux (gfortran 14.4.0 at `/sw/lux/gcc/14.4.0/bin`, engine builder, ~14 s); OpenMC blocked (parallel-only HDF5, 3.4 GB cross sections not fetched); no LAMMPS/EAM demo files; unit tests pass (SPECTRA-PKA 115, OpenMC 24 + 4 skipped) |
| `higher_level_dry_runs` | ran, pass | hierarchy coverage dry (cantor example), `resources plan/validate`, `properties plan`, AL `init-campaign`; AL `validate-config` needs a pw.x launcher, `active-learning run` not run (live) |
| `dft_128atom_test`, `dft_1024_scf`, `defect_migration`, `active_learning` | DFT ON (2026-12-04, user decision); not run by this campaign yet | launcher stays dry-run unless `--submit`; the last three keep `needs_approval`; `dft_1024_scf` is declared blocked until the 128-atom W-alloy result (separate run, pending) and a node-hour budget exist. Validated so far: the Lux launch recipe on a small phosphorene case only |
| LLM proxy one-token test | ran, pass | muse-spark answered 1 token (key length only); the proxy at :18181 listed muse-spark only, `ml4` was not listed; no W-alloy stage uses an LLM |

The full engine suite had 36 environment failures (torch/wheel missing, one realpath mismatch) unrelated to these stages.
An engine-level fix for test collection aborting when the Frontier pseudo directory is unreadable exists on fork branch
`fix/pseudo-validation-test-portability` @ cee03fd (not pushed; not needed for the pin).

## Blockers and Lux facts

1. **Lustre small-file slowness.** `prepare_campaign` took 3.5 s on node-local `/tmp` but did not finish 4 of 18 directories in
   580 s on Lustre. Stage scripts generate under `/tmp` and copy a tarball. Generated `pw.in` embeds `MATSIM_PSEUDO_DIR`: regenerate
   if that path changes. Never run recursive `find` on `/lustre/orion`.
2. **`qe/develop_omp5_76omp-lux-tuned` module load takes more than 25 s** (killed; rocm, amd-llvm, openmpi load in under 5 s); cause unknown,
   possibly a Lustre-backed modulefile. `check-lux-readiness.sh` hangs there.
3. **Radiation toolchain (corrected 2026-12-04):** gfortran is not missing: `/sw/lux/gcc/14.4.0/bin/gfortran` (GNU Fortran 14.4.0) exists; the gcc module just does not put it on PATH, which the earlier check missed. SPECTRA-PKA builds. OpenMC: all Lux `hdf5/1.14.6` modules are parallel builds and the shared builder forces `OPENMC_USE_MPI=off`, so CMake fails; also no cross sections (3.4 GB) or chain file. LAMMPS/EAM: not installed.
3b. **torch for the `properties run` stage:** the login-node venv has no torch; use the container mode (`MATSIM_CONTAINER=1`, `torch-container.md`). It also needs the HydraGNN overlay (`build-hydragnn-overlay.sh`) and the BEST6 checkpoint (not on Hugging Face; ask the ORNL authors).
4. **Multi-rank pw.x launch settings** (validated 2026-12-04): `OMP_NUM_THREADS=1`, no `OMP_PLACES`/`OMP_PROC_BIND`, `OMPI_MCA_coll_ucc_enable=0`; applied by `lux_srun_pw`. 8-rank 8-GPU lux-tuned run still to validate; see `../e3-qe-lux/KNOWLEDGE-BASE.md` section 2.1.
   The 128-atom W-alloy run that tests this is pending (separate run); until it passes, treat the 1,024-atom stage as blocked. Success is read from `pw.out` (`convergence has been achieved` and `JOB DONE`), never
   from the exit code (debug Open MPI exits 134).

## Frontier -> Lux adaptations

| Frontier guide | Lux |
|---|---|
| Account `LRN110`, pseudo cache under `/lustre/orion/lrn110/` (not readable) | `csc709` (default) or `ven136` as a per-job parameter (`sbatch -A "$ACCOUNT"`); verified pslibrary copy at `/lustre/orion/csc709/proj-shared/ashwinaji/ai4science/matsim-eval/pslibrary-1.0.0-pbe-paw` (`MATSIM_PSEUDO_DIR` default) |
| `deployments/frontier/...` | `campaigns/w-alloy-lux/deployments-lux/` (module chain, `lux-gpu-bind.sh`, 8 ranks x 1 thread per node) |
| `debug` QoS | partition `batch`; QoS from `sacctmgr`, never assumed |
| `.venv` from `install.sh` | engine Python env (`MATSIM_PY`) for login stages; Apptainer ROCm image only for GPU/MLIP stages |
| LLM stages | none today; proxy `http://login1:18181/v1` is reachable from compute nodes by hostname |

## Decisions (user)

- 2026-11-25: accounts `ven136`/`csc709`; start with a minimal node set; all stages in scope; account never in `#SBATCH`.
- 2026-12-04: "let DFT be on" (`resources.dft.enabled: true`); expensive stages keep `needs_approval` and the launcher stays dry-run by default.
- 2026-12-03: Studio owns the campaign declaration and Lux specifics; the engine owns the science; pin by commit; DFT off until the
  non-DFT stages are validated; W-alloy is now the top priority (the E3 pilot no longer gates it).

## Open questions

1. Which account (ven136 or csc709) has allocation and QoS for each stage? Check `sacctmgr`/`sinfo` before submitting.
2. Node budget for the full 1,024-atom SCF (needs explicit approval); the runbook cost table is a lower bound.
3. (Resolved 2026-12-04: engine named profile.) `electron_maxstep` now inherits the matsim-agents default of 200 (pin 446a375b; earlier runs used 150 and never reached it); the engine PR for the profile is not yet upstream.

## Remaining to stage before the 128-atom DFT test

1. Move the verified pslibrary copy to a stable Lux project-space path, set `MATSIM_PSEUDO_DIR`, regenerate inputs there (`pw.in` embeds the path).
2. Validate the 8-rank 8-GPU run with the new launch settings and resolve the qe module load hang; confirm `PW_BIN`.
3. Choose account (ven136 or csc709), QoS and partition from `sacctmgr`/`sinfo`; pass `-A "$ACCOUNT"` on the command line.
4. Decide cutoffs and k: 100/1200 Ry and 3x3x3 are provisional; the k-conv stage tests k only (a cutoff test, runbook 4b, is not in the upstream guide).
5. Radiation toolchain: a gfortran for SPECTRA-PKA, an OpenMC build with cross sections and chain file, LAMMPS, TENDL data (login node).
6. Torch/HydraGNN/MACE environment (ROCm SIF, pulled by `/run-campaign` when missing; MACE overlay) for the MLIP-driven stages (`properties run`, active learning); the W-alloy stages that run with DFT off do not need it.
7. Keep Lustre-heavy generation off `/lustre/orion`: generate on `/tmp`, copy a tarball.
