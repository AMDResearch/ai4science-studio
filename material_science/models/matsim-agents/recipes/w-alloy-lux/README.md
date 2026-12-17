# W-alloy campaign on Lux (top priority; keynote showcase)

**Status 2026-12-07: PR #50 extension stages merged (see "Extension stages"). Status 2026-12-04: offline stages re-run at engine b09096cf (CPU only, no Slurm, no pw.x), same results as at 501f117. DFT is switched ON in the campaign (user decision), still dry-run by default; the Lux QE launch recipe is validated on a small phosphorene case, the 128-atom W-alloy test is still pending, so no W-alloy DFT result exists yet.** Research and engineering use only.

Declared in Studio as `campaigns/w-alloy-lux/campaign.yaml`: engine pinned (2026-12-14, merge of Max's branch) to `5302744e8c5a879a9d399c7df9e7425a76f31e4d` (`ORNL/matsim-agents` main: 052a62a, the merge of PR B #168 on top of PR A #167, plus #171-#196; Max's pin, needed by his `relax.force_growth_threshold` config keys). Before it the pin was `052a62a` (its `src/` tree is identical to the interim fork pin `966ea41b` used for the Phase 4 validation), and before that the interim fork commit `966ea41b` (`ashwinma/matsim-agents`, branch `feature/prepare-verb-and-overlay`), and before it `d48ea6a537765a624daec58fe8c83a4e21172b00` (`ORNL/matsim-agents` main after #166, which contains the named QE SCF-solver profile as #163; PR #83 is
already merged). Earlier pins: `d48ea6a5`, `446a375b` (fork `feature/scf-profile-on-ornl-main`, ORNL main `2995ab16` plus the profile commits), `b87b4ff5`, `b09096cf`, `501f117`. Max's PR #50 branch is pinned to ORNL main `dac60a5d` (after #165); this branch pins `d48ea6a5` (dac60a5d plus #166, a CI fix), so the engine side of the stages that need ORNL #159-#165 (see "Engine pin" below) is present; they still wait for inputs or a qualified model. Site overlay
`sites/lux.yaml`, DFT stages enabled by `resources.dft.enabled: true` (2026-12-04). See `docs/campaign-layering.md`.
Integrated 2026-12-06 (scripts only, nothing run on compute): QE checkpoint segments for the 1,024-atom SCF (opt-in with `QE_CHECKPOINT=1` since 2026-12-07; untested with our Lux launch stack), the `finetune` stage
(node_sum, magnetic-moment inputs, `gate-magnetic.yaml` in mlip_qualification), and the exploratory `kinetics_sources` and
`cluster_dynamics` stages, which stay BLOCKED (exit 5) until their campaign decisions are set; see `runbook.md`.
Dry run: `/run-campaign w-alloy-lux` or `tools/hpc/campaign_launch.sh campaigns/w-alloy-lux/campaign.yaml --stage <id>`.
Lux launchers live in Studio: `campaigns/w-alloy-lux/{stages,deployments-lux,config}`; `runbook.md` (stage plan, node-hour
lower bounds) and `adaptation.md` (24 Frontier-specific items and their Lux replacements) sit next to this file.

Upstream reference: `docs/workflows/w-alloy-first-test.md` at the pinned commit. Target: BCC W640Ta128Cr64V96Hf32Mo64,
8x8x8 cells, 1,024 sites, a = 3.16 A, ten pslibrary 1.0.0 PBE PAW UPFs (W Ta Cr V Hf Mo Re Os H He). The 100K-agent demonstration
is a north star, not a current requirement; the focus is correctness of the campaign.

## Engine protocol at the pin

Cutoffs 180/2160 Ry and the k floor are the owner's decision of 2026-12-05 for every campaign calculation, not conditional on a test
run: k-points no coarser than 6x6x6 on the 54-site cell (|b_i|/n_i <= 0.1105 2pi/A, n*L >= 57 A). The 1,024-site cell keeps 3x3x3
(n*L = 76 A, denser than the floor). Evidence: engine `docs/hydragnn-finetune-dataset-protocol.md` ("Round-0 k-point and cutoff
checks") and `examples/fusion_bcc_1024/dft-parameterization.md`. degauss 0.010 (mv) stays until the smearing scan reports;
conv_thr 1e-9, mixing_beta 0.1 (every W-alloy DFT calculation, including active-learning labels; owner decision 2026-12-08). The former 100/1200 Ry is retired. A magnetism
block (Cr, starting 0.1) prepares every structure nonmagnetic, ferromagnetic and antiferromagnetic: **18 prepared entries
(15 SCF + 3 NEB), none `INPUT_BLOCKED`**. Directories are state-qualified (`vacancy_nonmagnetic`, ...). Minimum pseudopotential
cutoffs (53.793/645.077 Ry) are enforced in code. No converged 1,024-atom QE result exists. The former 51/650 Ry, 2x2x2 and nine-entry
guide are obsolete. Physics lives in the engine; AI4Science Studio never overrides it. The Lux SCF-solver settings (mixing_beta 0.1, mixing_ndim 12,
electron_maxstep 200, inherited from the matsim-agents default since pin 446a375b (unchanged at d48ea6a5); earlier k4/k6/k8, cutoff and vacancy runs used 150 with conv_thr 1e-7 and never reached the limit, 42 iterations) are an engine-owned named profile, `hard-metal-conservative`, selected by `engine.scf_profile` in `campaign.yaml`;
nothing rewrites a generated `pw.in`.

## Status and results of offline checks

| Stage (campaign id) | Status | Evidence |
|---|---|---|
| `stage_pseudopotentials` (optional) | ran | 10/10 UPFs sha256-match the engine manifest; copy at the `MATSIM_PSEUDO_DIR` default in `campaign.yaml` (move to a stable project path before compute) |
| `offline_checks` | ran, pass | `validate` exit 0 (1,024 sites, repeats 8,8,8), `plan` exit 0, pytest subset 37 passed |
| `generate_inputs` | ran, pass (2026-12-04, at 100/1200 Ry; regenerate at the pin for 180/2160 Ry, conv_thr 1e-9 and the engine-owned SCF profile) | 18 entries PREPARED, pw.in sanity (nat, cutoffs, K_POINTS 3 3 3, UPFs present) |
| `radiation_inputs` | SPECTRA-PKA and OpenMC built by the engine's Lux builders (#116/#117; gfortran 14.4.0 is at `/sw/lux/gcc/14.4.0/bin`, not on PATH); no LAMMPS/EAM demo files on Lux; unit tests pass (SPECTRA-PKA 115, OpenMC 24 + 4 skipped) |
| `higher_level_dry_runs` | ran, pass | hierarchy coverage dry (cantor example), `resources plan/validate`, `properties plan`, AL `init-campaign`; AL `validate-config` needs a pw.x launcher, `active-learning run` not run (live) |
| `defect_migration`, `active_learning` (the 1,024-atom SCF is hand-run, not a stage) | enabled (DFT), not run | `dft.enabled: true` by user decision 2026-12-04 (was off; multi-rank pw.x slowness of 2026-12-03 not re-tested on the new QE build); 1,024-atom SCF and later stages need approval |
| LLM proxy one-token test | ran, pass | muse-spark answered 1 token (key length only); the proxy at :18181 listed muse-spark only, `ml4` was not listed; no W-alloy stage uses an LLM |

The full engine suite had 36 environment failures (torch/wheel missing, one realpath mismatch) unrelated to these stages.
An engine-level fix for test collection aborting when the Frontier pseudo directory is unreadable exists on fork branch
`fix/pseudo-validation-test-portability` @ cee03fd (not pushed; not needed for the pin).

## Extension stages (PR #50)

Stages 3-7 of the follow-on plan (host_properties, alloy_sro_mc, finite_temperature, cascades, defect_catalog, defect_neb_mlip, kmc) are declared in `campaigns/w-alloy-lux/campaign.yaml` with scripts and drafts; see runbook.md, "Extension". Nothing has been run; the last three need the engine kinetics/defect-catalog PR (their configs now match its real schemas; dry runs verified on engine branch kinetics-kmc-defect-catalog).

## Engine pin and the PR #50 stages

`engine.commit` is `5302744e` (ORNL main; Max's pin; bumped 2026-12-14 from `052a62a`, ORNL main with PRs #167 and #168, which was bumped from the interim fork pin `966ea41b`, whose `src/` tree it matches; `d48ea6a5` = ORNL main after #166 is its ancestor, so everything said below about the `d48ea6a5` engine holds at `966ea41b`). `d48ea6a5` was bumped 2026-12-07 from `446a375b`, which was ORNL main `2995ab16` plus our SCF-profile commits; ORNL merged that profile as #163). Max's branch pins `dac60a5d` (after #165). Last checked at 446a375b
(2026-12-07, stage scripts in plan mode, nothing submitted); the table now also gives the state at d48ea6a5 (engine capability checked by `--help` probes and file checks against a clean d48ea6a5 checkout; the stage scripts were not run):

| Stage | At 446a375b | At d48ea6a5 |
|---|---|---|
| `material_classification` | BLOCKED, exit 6: `examples/materials_classification_runner.py` absent (engine #161/#162) | engine runner present (`--cascade-report` found); `blocked:` in campaign.yaml: needs the cascade report and `cluster-dynamics/out/cluster-dynamics.json` (exit 3), which need a qualified model |
| `alloy_elastic` | BLOCKED, exit 6: `scripts/diagnostics/alloy_elastic.py` absent (#162) | engine script present; plan mode needs no model; `RUN=1` needs a qualified model (exit 8 without) |
| `competing_phases`, `transmutation_timeline` | BLOCKED, exit 6: `thermodynamics competing-phases-*` and `inventory transmutation-timeline` absent (#164) | engine subcommands present (`--help` probes pass). competing_phases: plan mode needs no model, `RUN=1` needs a qualified model. transmutation_timeline: `blocked:` in campaign.yaml, needs `INVENTORY_JSON`, `SPECTRUM_KIND`, `TIMELINE_CITATION` (exit 3) |
| `defect_catalog` | runs; `catalog plan` 180 entries at d48ea6a5 including the 12 He/H bubble entries (#164); the stage no longer drops `bubbles:` | same |
| `active_learning` | runs (prepare only); the production template `campaigns/wtacrvhfmo/al.yaml` (#165) is absent, so it is not copied | the template exists and is copied as `al-production.yaml` (a template, not validated here) |
| all other new stages | work in plan mode (the kinetics verbs `write-yields`, `build-sources`, `cluster-dynamics` and the `finetune` scripts exist at the pin) | same |

The pin was moved to `d48ea6a5` on 2026-12-07 in a separate change (`tools/hpc/pin_bump_check.sh`: only the pin lines and the HEADER line of the input golden changed; the generated W-alloy inputs are byte-identical). New at this pin and not exercised on our side: QE FM-collapse detection and a spin-polarized SCF-mixing fallback (#160), which act on spin-polarized runs; our nonmagnetic k4 runs are expected to be unaffected (see the pin-2 smoke log). `require_engine_pin` in

The pin was moved on 2026-12-08 to the interim fork commit `966ea41b` (`ashwinma/matsim-agents` `feature/prepare-verb-and-overlay`, stacked on `feature/sidecars-and-passthrough` `750b0cec`, on ORNL main `d48ea6a5`; S7 ancestry holds), and on 2026-12-14 to ORNL main `052a62a`, after ORNL merged both matsim-agents PRs (#167, #168) on 2026-12-08; each in a separate change (`tools/hpc/pin_bump_check.sh`). The ORNL commit `0e3afcc` (#167) and `052a62a` (#168) carry the same `src/` content as `966ea41b`; only `tests/test_dft_prepare_verb.py` differs. At each new pin the generated `pw.in`, `structure.extxyz`/`initial`/`final` files and the manifests are byte-identical (the S5a listing hashes only `pw.in` and the structure files); matsim-agents writes a `workload.json` next to each prepared calculation (not listed by the S5 golden). ORNL main has moved on since (later commits such as the QE label fingerprint #185, `MATSIM_PY` #183 and checkpoint-restart #178 are not in the pin and are untested with our launch stack).
`stages/_common.sh` reads `engine.commit` from `campaign.yaml`, so no second pin value exists.

## Blockers and Lux facts

1. **Lustre small-file slowness.** `prepare_campaign` took 3.5 s on node-local `/tmp` but did not finish 4 of 18 directories in
   580 s on Lustre. Stage scripts generate under `/tmp` and copy a tarball. Generated `pw.in` embeds `MATSIM_PSEUDO_DIR`: regenerate
   if that path changes. Never run recursive `find` on `/lustre/orion`.
2. **`qe/develop_omp5_76omp-lux-tuned` module load takes more than 25 s** (killed; rocm, amd-llvm, openmpi load in under 5 s); cause unknown,
   possibly a Lustre-backed modulefile. `check-lux-readiness.sh` hangs there.
3. **Radiation toolchain (corrected 2026-12-04):** gfortran is not missing: `/sw/lux/gcc/14.4.0/bin/gfortran` (GNU Fortran 14.4.0) exists; the gcc module just does not put it on PATH, which the earlier check missed. SPECTRA-PKA builds. OpenMC: all Lux `hdf5/1.14.6` modules are parallel builds and the shared builder forces `OPENMC_USE_MPI=off`, so CMake fails with them; the engine's Lux builder at the pin (#117) installs a serial HDF5 instead (`setup/build-openmc-lux.sh`). LAMMPS/EAM: not installed.
3b. **torch for the `properties run` stage:** the login-node venv has no torch; use the container mode (`MATSIM_CONTAINER=1`, `torch-container.md`). It also needs the HydraGNN overlay (`build-hydragnn-overlay.sh`) and the BEST6 checkpoint (not on Hugging Face; ask the ORNL authors).
4. **Multi-rank pw.x is extremely slow on Lux** since about 2026-11-20 (single-rank only); see `../e3-qe-lux/KNOWLEDGE-BASE.md` section 2.
   This blocked the 1,024-atom stage; not re-tested on the new QE build (multi-rank 8-GPU k-pool runs of 54-site cells work in the engine round-0 jobs). Success is read from `pw.out` (`convergence has been achieved` and `JOB DONE`), never
   from the exit code (the old debug Open MPI exited 134; the new QE stack exits 0).

## Frontier -> Lux adaptations

| Frontier guide | Lux |
|---|---|
| Account `LRN110`, pseudo cache under `/lustre/orion/lrn110/` (not readable) | `csc709` (site default), `ven136` or `lrn130` as a per-job parameter (`sbatch -A "$ACCOUNT"`); verified pslibrary copy, `MATSIM_PSEUDO_DIR` |
| `deployments/frontier/...` | `campaigns/w-alloy-lux/deployments-lux/` (matsim-agents Lux QE launcher: one rank per GPU, k-point pools) |
| `debug` QoS | partition `batch`; QoS from `sacctmgr`, never assumed |
| `.venv` from `install.sh` | engine Python env (`MATSIM_PY`) for login stages; Apptainer ROCm image only for GPU/MLIP stages |
| LLM stages | none today; the LLM bindings read `AMSC_TOKEN` (claude-*-amazon through the AmSC gateway) and `IGNITE_TOKEN` (muse-spark, ml4 on the Ignite direct URL, reachable from compute nodes per the owner, 2026-12-15); the older login1 proxy is no longer the default |

## Decisions (user)

- 2026-11-25: accounts `ven136`/`csc709`; start with a minimal node set; all stages in scope; account never in `#SBATCH`.
- 2026-12-04: DFT turned ON (`dft.enabled: true`) after the Lux QE GPU build in matsim-agents (#107-#115) was validated.
- 2026-12-04 (later): DFT paused (`dft.enabled: false`) while an optimized QE GPU build was developed, then turned ON again the same day.
- 2026-12-05 (owner): 180/2160 Ry and the k floor (6x6x6 on 54 sites) for every campaign calculation, the 1,024-site production
  included; not conditional on a test run. The 128-atom k-point test stage (`dft_128atom_test`) and its gate on `dft_1024_scf` were
  dropped, with the kconv launcher, job script and prepare mode. The 1,024 job default is now 8 nodes, 2 pools of 4 nodes.
- 2026-12-08 (owner): 1,024-atom `pw.x` runs, pristine or defected, use 16 nodes (128 GPU ranks, 4 pools of 4 nodes);
  replaces the 8-node default. Basis: 4/8/16-node runs of a 1,024-atom W-alloy SCF (engine docs/quantum-espresso-lux.md).
- 2026-12-08 (Studio, this branch): the 1,024-atom QE inputs come only from `matsim-agents dft prepare campaign` on the engine's own file plus the site overlay; the deployment copies `config/campaign-lux.yaml` and `config/application-lux.yaml` are deleted. The k-point test launcher (`submit-qe-kconv-lux.sh`, `prepare-walloy-lux.sh kconv`) is kept for hand-run tests although `dft_128atom_test` is no longer a campaign stage (stages `dft_128atom_test` and `dft_1024_scf` removed 2026-12-15 on the user's decision, following Max; the launchers read the launch-plan row by workload size).
- 2026-12-15 (owner decision, Max's measurements): the fixed 1-node `-npool 8` shape is validated up to 128 atoms only; at 250 atoms the host runs out of
  memory (8 ranks per node, ~494 GB peak per rank) and at 432 atoms a 32-bit record overflows with 3 ranks per pool (pw.x stops in `open_buffer`). The launch
  wrappers refuse any cell above 128 atoms without a validated `resources.dft.workloads` row of more than 1 node (see docs/campaign-layering.md, "Size guard").
- 2026-12-03: Studio owns the campaign declaration and Lux specifics; the engine owns the science; pin by commit; DFT off until the
  non-DFT stages are validated; W-alloy is now the top priority (the E3 pilot no longer gates it).

## Open questions

1. Which account (ven136 or csc709) has allocation and QoS for each stage? Check `sacctmgr`/`sinfo` before submitting.
2. Node budget for the full 1,024-atom SCF (needs explicit approval); the runbook cost table is a lower bound.
3. (Resolved 2026-12-04: engine named profile.) `electron_maxstep` now inherits the matsim-agents default of 200 (pin 446a375b and d48ea6a5; earlier runs used 150 and never reached it); the engine PR for the profile is not yet upstream.

## Remaining to stage before the 1,024-atom DFT SCF

1. Move the verified pslibrary copy to a stable Lux project-space path, set `MATSIM_PSEUDO_DIR`, regenerate inputs there (`pw.in` embeds the path).
2. Validate the 8-rank 8-GPU run with the new launch settings and resolve the qe module load hang; confirm `PW_BIN`.
3. Choose account (ven136 or csc709), QoS and partition from `sacctmgr`/`sinfo`; pass `-A "$ACCOUNT"` on the command line.
4. Regenerate the inputs at the pin (`generate_inputs`): 180/2160 Ry (owner decision, applied 2026-12-07), 3x3x3 for now.
5. Radiation toolchain: a gfortran for SPECTRA-PKA, an OpenMC build with cross sections and chain file, LAMMPS, TENDL data (login node).
6. Torch/HydraGNN/MACE environment (ROCm SIF, pulled by `/run-campaign` when missing; MACE overlay) for the MLIP-driven stages (`properties run`, active learning); the W-alloy stages that run with DFT off do not need it.
7. Keep Lustre-heavy generation off `/lustre/orion`: generate on `/tmp`, copy a tarball.
