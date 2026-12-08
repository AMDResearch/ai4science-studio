# W-alloy campaign on Lux: stage runbook

Companion to [w-alloy-first-test.md](w-alloy-first-test.md) (Frontier) and
[w-alloy-lux-adaptation.md](w-alloy-lux-adaptation.md). **Status: offline checks run, no compute submitted.** Do not start any stage with compute until the campaign
owner releases it.

> **Pinned to matsim-agents `origin/main` b09096cf (2026-12-04; offline results identical to 501f117, 2026-12-03).** The campaign moved after the first version of
> this runbook: cutoffs 180/2160 Ry since 2026-12-07 (owner decision; unvalidated on our side; 100/1200 Ry before, 51/650 originally), degauss 0.010 Ry (not 0.02), `conv_thr` 1e-9 (not 1e-6; the 2026-12-04 runs used 1e-7),
> k-mesh 3x3x3 (not 2x2x2), Hf and Mo added to the alloy and the pslibrary manifest (ten UPFs, hashes in
> `deployments/common/pseudopotentials/pslibrary-1.0.0-pbe-paw.yaml`), a `magnetism` block that prepares
> nonmagnetic, ferromagnetic and antiferromagnetic inputs for every structure (15 SCF inputs plus 3 NEB records,
> not nine), pseudopotential cutoff minima enforced in code (53.8/645 Ry), and state-qualified directory names
> (`vacancy_nonmagnetic`, not `vacancy`). Numbers below that mention 50/360, 51/650, 2x2x2 or "nine entries" were
> written for the old campaign; the cost table is a lower bound for the new cutoffs (see the note under it).
> Offline results: `OFFLINE-CHECKS.md` next to this file's staging copy.

Conventions: run from the repository root. Accounts `csc709` (default since 2026-12-04) or `ven136`, always on the command line.
Submit wrappers print the command unless `SUBMIT=1`.

```bash
export PROJECT_ROOT=$PWD
export MATSIM_PY=<python with ase, numpy, pydantic, pyyaml>        # host python; no container needed
export MATSIM_PSEUDO_DIR=<Lux project-space dir holding the pslibrary 1.0.0 UPFs>
export PW_BIN=<pw.x of the qe/develop_omp5_76omp-lux-tuned module>   # or leave unset: QE76_ROOT/bin/pw.x
```

## Cost estimates (read this first)

These are **estimates, not measurements**. Basis: E3 measured costs on Lux, 1 node (8 ranks) per run:
BCC refractory 128 atoms, 1,568-1,632 electrons, 2x2x2 mesh (8 k-points), 50/360 Ry: median 18.4 min (14.9-24.9),
60-114 SCF iterations (median 80). Scaling assumptions, each uncertain:

- Cost per SCF scales with the number of irreducible k-points (random alloy: no symmetry, time reversal only: 4x4x4 = 36,
  6x6x6 = 112, 8x8x8 = 260 points) and is split almost linearly across pools (one pool per node).
- The W-alloy cell has about 1,756 valence electrons (128 atoms, PSlibrary W 14, Ta 13, Cr 14, V 13, Hf 12, Mo 14) and a
  denser FFT grid (ecutrho 650 against 360 Ry in the E3 BCC set); factor 1.5-2.5 on wall time for that.
  **The campaign now uses 180/2160 Ry (100/1200 Ry until 2026-12-07), which is about 6.8x the plane waves and 6x the density grid of the E3 50/360 Ry
  basis (2.8x and 3.3x at 100/1200): multiply every row below by roughly 3-6 at 100/1200 and by more at 180/2160. The rows are lower bounds, not estimates for the current inputs.**
- 1,024 atoms: 8x atoms, 14 irreducible k-points for the configured 3x3x3 mesh (27 points, time reversal only); per k-point cost grows as N^2.5 to N^3 (181x-512x), iterations 1.0-1.5x.
- No GPU memory, parallel-efficiency or startup (`wfcinit`) measurement exists for 1,024 atoms.

| Stage | Resource | Node-hours (low - high) | Note |
| --- | --- | --- | --- |
| 1-3 setup, offline checks, input generation | login node | 0 | CPU minutes |
| 4a k4 (36 k-points) | 1 node, npool 1 | 2 - 3.5 | 1.4 node-h at E3 BCC cost, x1.5-2.5 |
| 4a k6 (112 k-points) | 2 nodes, npool 2 (estimate) | 6 - 10 (estimate) | measured 2026-12-04: 3 nodes, npool 24, 73 min = 3.7 node-hours at `OMP_NUM_THREADS=1`, well under the estimate |
| 4a k8 (260 k-points) | 4 nodes, npool 4 | 15 - 24 | wall 4-6 h |
| 4a total | | about 23 - 38 | |
| 4b cutoff test, k4 at a cutoff pair other than the configured 180/2160 Ry | 1 node | not estimated | extra over 4a; cutoffs are the open scientific item (our own study stopped at 160/1920; 180/2160 is unvalidated here) |
| 5a 3-iteration timing probe, 1,024 atoms | 8 nodes, 2 h cap | up to 16 | measures per-iteration time and memory |
| 5b one full 1,024-atom SCF | 8 nodes, npool 4 x 16 ranks | unknown (order 10^3 node-hours at `OMP_NUM_THREADS=1`; the old 80 - 600 estimate was wrong) | npool 8 x 8 ranks needs 338 GB/rank (no margin) and npool = ranks 2.6 TB/rank; npool 4 x 16 ranks fits memory (QE estimate 209.5 GB/rank, node ceiling about 330). 5a (34 min on 8 nodes at OMP=1) did not reach SCF iteration 1, so the 24 h limit is likely exceeded at OMP=1; wall time is pending a 16-thread probe (needs approval). npool is capped at 14 by the irreducible k-points. Expect a ~3.5 TB wavefunction `.save` on Lustre. Do not submit as configured |
| 5c 15 SCF inputs (5 structures x nonmagnetic, ferromagnetic, antiferromagnetic) | | 15 x the single-SCF cost | pristine nonmagnetic first; magnetic states only after the nonmagnetic one converges |
| 6 defect NEB (3 paths, relaxed endpoints) | | 10^3 - 10^5, very low confidence | every image is a 1,023-1,025-atom SCF; not plannable until 5a/5b exist |
| 7 SPECTRA-PKA, OpenMC | login / 1 CPU node | < 1 each | smoke scale |
| 8 higher-level stages | per E3 AL budget | not estimated | dispatch needs approval fields set |

Reference for stage 8 sizing: the E3 pilot allocation was 8 nodes x 8 GPUs for 64-structure rounds.

## Stage 0: preparation done in this branch

Files under `campaigns/w-alloy-lux/deployments-lux/`, the deployment copy `campaign-lux.yaml` (since deleted), these docs. Nothing run.

## Stage 1: setup (login node, no allocation)

1. Stage the pseudopotentials: `bash campaigns/w-alloy-lux/deployments-lux/setup/stage-pseudopotentials-lux.sh` (login node; needs the
   `MATSIM_PSEUDO_DIR` target). Compare the resulting `SHA256SUMS` with the Frontier copy.
2. `bash campaigns/w-alloy-lux/deployments-lux/setup/check-lux-readiness.sh` (read-only). Every line must be OK.
3. Look up, do not guess: `sinfo`, `sacctmgr show qos`, `sacctmgr show assoc user=$USER` for `ven136` and `csc709`.
   Record the QoS name, the walltime limit and the node limit you will use. At preparation time `sinfo` showed one
   partition, `batch`, 1-day limit, 504 nodes; `sacctmgr` showed `normal`. Nothing else is assumed.
4. `module avail qe rocm amd-llvm openmpi ucx ucc` and confirm the six modules in `lux-qe-env.sh`.

Checklist before leaving stage 1: pw.x executable; `pw.x` resolvable (`lux-gpu-bind.sh` binds GPUs); six alloy UPFs present and hashed;
`MATSIM_PY` imports `matsim_agents` with `PYTHONPATH=$PWD/src`; account is a valid association.

## Stage 2: offline checks (login node)

Run the guide's `validate` and `plan` commands and its pytest list exactly as in the guide, with `campaign.yaml`
replaced by the engine's `examples/fusion_bcc_1024/campaign.yaml` (plus the overlay of `prepare-walloy-lux.sh`) where a path is given. These need no GPU. (They were NOT run while preparing this
branch.) The Frontier statement "`capabilities check` shows `dft qe missing`" is expected until the Lux step wrapper
is wired; the sbatch route below does not need it.

## Stage 3: 1,024-atom input generation (login node)

```bash
bash campaigns/w-alloy-lux/deployments-lux/launchers/prepare-walloy-lux.sh full runs/campaigns/wtacrvhfmo-1024-lux
```

Since the pin 966ea41b the launcher runs `matsim-agents dft prepare campaign` on the engine's own `examples/fusion_bcc_1024/campaign.yaml` with the site overlay (`--set campaign_id/slurm.*/qe.conv_thr_ry`, `--scf-profile`) and writes `prepared_manifest.json` and a `workload.json` per calculation (paths relative to the output directory); `AI4S_PREPARE_LEGACY=1` restores the previous path. Expect the guide's table on origin/main (501f117 and b09096cf): 18 entries (15 SCF in nonmagnetic, ferromagnetic and antiferromagnetic
states, 3 NEB), all PREPARED, with 1022-1025 atoms. Verified offline on Lux (see OFFLINE-CHECKS.md).
`INPUT_BLOCKED: missing pseudopotentials` means `MATSIM_PSEUDO_DIR` is wrong. The override step patches `pw.in` of the
fifteen SCF directories (every `*/pw.in` except `neb_*`) (beta 0.1, ndim 12, maxstep 200 since pin 446a375b; 150 before) and writes `pw.in.overrides.json`. Do not patch NEB endpoint inputs.

## Stage 4a: 128-atom k-point convergence (smallest real compute)

```bash
bash campaigns/w-alloy-lux/deployments-lux/launchers/prepare-walloy-lux.sh kconv runs/campaigns/wtacrvhfmo-kconv-lux
# print, then (when released) submit, smallest job first:
ACCOUNT=csc709 KCONV_DIR=$PWD/runs/campaigns/wtacrvhfmo-kconv-lux MESHES="4" NODES=1 WALLTIME=04:00:00 \
  bash campaigns/w-alloy-lux/deployments-lux/launchers/submit-qe-kconv-lux.sh          # add SUBMIT=1 to submit; QOS=<verified name> if needed
# then k6 on NODES=2 WALLTIME=08:00:00, then k8 on NODES=4 WALLTIME=10:00:00
bash campaigns/w-alloy-lux/deployments-lux/launchers/check-pw-out.sh runs/campaigns/wtacrvhfmo-kconv-lux/k*/pw.out
$MATSIM_PY scripts/qe_kpoint_convergence.py analyze --out runs/campaigns/wtacrvhfmo-kconv-lux
```

Pass criterion (from the guide): each `pw.out` has `convergence has been achieved` and `JOB DONE`. Beyond that,
the convergence thresholds are for the science owner to set (the E3 gates are force 0.02 eV/A, energy 0.1 eV/atom for
promotion; a k-point test usually asks for much tighter differences). Record wall time, SCF iteration count and the
`Threads`/MPI lines of the first `pw.out` to confirm 8 ranks x 16 threads.

Checklist before each 4a submission: readiness report all OK; the wrapper dry-run printed an `-A` account and no
`#SBATCH -A` exists; the mesh's input has `mixing_ndim = 12` (from the engine profile `hard-metal-conservative`; if it is missing the stage did not receive `AI4S_SCF_PROFILE`); for k6/k8 the previous mesh passed; log directory is the submit
directory (relative `-o/-e`).

If SCF stalls (energy residual plateau): do not loosen `conv_thr` silently. Try a smaller beta, local-TF mixing,
or more steps. Do that by adding or changing a named engine profile (reviewed in the engine), not by editing the input, and record that the label is pilot-only. If it diverges early,
check the starting magnetization and the pseudopotential list first.

## Stage 4b: cutoff convergence (not in the upstream guide; recommended)

Generate a variant with `ecutwfc_ry` and `ecutrho_ry` changed through the overlay (for example 160/1920 Ry, 120/1440 Ry or 100/1200 Ry for the
cheaper side), run `AI4S_PREPARE_SET="qe.ecutwfc_ry=160 qe.ecutrho_ry=1920" prepare-walloy-lux.sh kconv <other dir>` and run only `MESHES="4"`. Compare energy, forces
and stress with the 180/2160 k4 result (the 2026-12-04 k4 results are at 100/1200 and below). Add a Re/Os/H/He check (the Os header suggests 53.8 Ry wfc; this is below 100 Ry). Keep the two cutoff sets in separate output
directories; never mix labels.

k-points at 04e7e7a (checked 2026-12-04 with spglib on the generated inputs; the cells are random alloys with no spatial symmetry, P1, so only time reversal reduces the mesh):
the 1,024-atom 3x3x3 mesh has 14 irreducible k-points (n*L = 76 A).
The ferromagnetic and antiferromagnetic inputs use nspin=2, for which QE doubles the list (`set_kup_and_kdw`: spin-up block, then spin-down block) before dividing it over pools (`divide_et_impera`, contiguous blocks), so those have 28; with 2 pools one pool gets all spin-up and the other all spin-down (checked in the QE source used for the Lux build).
A pool count must divide the rank count and should not exceed these numbers; 2 pools split 14 or 28 evenly.

## Stage 5: full 1,024-atom SCF

Gate: stage 4a (and ideally 4b) passed; an approved node-hour budget and QoS; stage 5a timing known.

```bash
# 5a probe (NOT a result): a throw-away copy of the input stopped after 3 SCF steps, 8 nodes, 2 h.
# AI4Science Studio has no tool for this since apply_scf_overrides.py was removed; hand-edit the copy only:
mkdir -p runs/campaigns/probe && cp -r runs/campaigns/wtacrvhfmo-1024-lux/pristine_nonmagnetic runs/campaigns/probe/
sed -i 's/^\( *electron_maxstep *= *\)[0-9]*/\13/' runs/campaigns/probe/pristine_nonmagnetic/pw.in
ACCOUNT=csc709 CALC_DIR=$PWD/runs/campaigns/probe/pristine_nonmagnetic NODES=8 WALLTIME=02:00:00 \
  bash campaigns/w-alloy-lux/deployments-lux/launchers/submit-qe-1024-lux.sh
```

The probe ends "convergence NOT achieved" by design, so the job script reports FAILED; read `pw.out` for time per iteration,
`wfcinit` time and memory, then extrapolate (iterations 60-114). Choose nodes and walltime from that; if the
extrapolated wall exceeds 24 h, the job needs more than one submission: see the checkpoint note below.
Then, with the approved budget: `CALC_DIR=<...>/pristine_nonmagnetic NODES=<n> WALLTIME=<limit> submit-qe-1024-lux.sh`.
The script refuses a `pw.in` that is not a full-size cell and passes only on both success strings in the whole output.

Checkpoint/restart (engine #143/#148, OPT-IN since 2026-12-07: `QE_CHECKPOINT=1`; the default `QE_CHECKPOINT=0` runs pw.x once, because segment restarts are untested with our launch stack on Lux): with `QE_CHECKPOINT=1`, `qe_1024_job.sbatch` runs pw.x
through `qe_segments.py` with `campaigns/w-alloy-lux/config/qe-checkpoint-lux.yaml` (segment_sec 3600, margin_sec 900,
max_segments 48; the engine round-0 values). Each segment stops at 1 h and is relaunched at once in the same job, so a crash
loses at most an hour. At the job end the job exits 75 with the restart state saved: resubmit the same `CALC_DIR` (with approval)
to resume. Only `max_seconds` and the restart keys change per segment; the gate-validated `pw.in` is restored between segments
and its checksum is kept in `pw.in.sha256`. No physics key changes.

## Stage 6: defect migration

Relax defect endpoints first (relaxations are many SCFs; see estimate), then `matsim-agents neb prepare|validate|inspect|resume`.
The NEB driver path on Lux needs a QE step launcher: use the Lux step wrapper from `feature/lux-qe-preset`
(`_qe-step-lux.sh`, which already fails loudly on non-contiguous GPU masks). Barriers from this chain are at most `unqualified`.

## Stage 7: radiation inputs

- SPECTRA-PKA: `MATSIM_AGENTS_REPO=<engine at pin> bash campaigns/w-alloy-lux/deployments-lux/setup/build-spectra-pka-lux.sh` (login node; delegates to the engine's builder; gfortran 14.4.0 is at `/sw/lux/gcc/14.4.0/bin`, not on PATH; built in ~14 s on 2026-12-04, ZR.indexes identical), obtain `pkas.zip` (adaptation item 21), then
  `matsim-agents external spectra-pka check|prepare|run -c examples/external/spectra-pka/campaign.yaml` (dry run unless `--execute`).
  Compare the smoke output with the Frontier record.
- OpenMC: `MATSIM_AGENTS_REPO=... OPENMC_BASE_PYTHON=... bash campaigns/w-alloy-lux/deployments-lux/setup/build-openmc-lux.sh`
  (runs the engine's `deployments/lux/setup/build-openmc-lux.sh`; a serial HDF5 is installed when `OPENMC_HDF5_ROOT` is unset,
  and `OPENMC_USE_DAGMC=1` adds the DAGMC build for CAD geometry), then `examples/external/openmc_activation.py`.
- 3D sector spectrum (optional stage `demo_sector_transport`): `MATSIM_AGENTS_REPO=... bash campaigns/w-alloy-lux/deployments-lux/setup/build-cad-dagmc-lux.sh`
  (login node, internet, conda; builds `.hpc-build/lux/cad-dagmc`) plus the DAGMC OpenMC (`OPENMC_USE_DAGMC=1` with `build-openmc-lux.sh`). Unvalidated generic EU-DEMO sector.

## Stage 8: higher-level stages

Active learning, hierarchical transfer and the radiation-damage chain are dry runs by default; dispatch requires `approved_by`,
a node-hour budget (hierarchy) or `dispatch=True` (radiation). For anything that runs MLIPs on Lux reuse the E3-QE pattern:
driver inside the ROCm Apptainer image with the host Slurm client bridged in (bind `srun`, `scontrol`, the Slurm library directory
and `/run/munge`; set `SLURM_CONF` and `LD_LIBRARY_PATH`; `scontrol` is not in the image unless bound), QE steps through
the host `_qe-step-lux.sh`, a host-side worker python wrapper for `MATSIM_E3_MLIP_WORKER_PYTHON`, and `MIOPEN_USER_DB_PATH`
under `/tmp`. The working example is the E3 pilot launcher set in the matsim-eval workspace (`ctr.sh`, `worker-python.sh`,
`sbatch_pilot.sh`). Its sbatch embeds `-A` and an absolute `-o`; do not copy those into `deployments/`.

## Stage 9: check results

`matsim-agents status` and `evidence RUN_ID` as in the guide. Read the whole `pw.out`; record `git rev-parse HEAD`, `input_sha256`
and the override hash. Treat nothing as a scientific result until cutoffs and k-points are converged and the SCF residual is
reported (a pilot-only loose `conv_thr` is not a qualified label).

## Open questions and blockers

1. Pseudopotentials: a verified copy (ten UPFs, sha256 equal to the matsim-agents manifest) exists at the offline-check
   directory documented in OFFLINE-CHECKS.md; stage it in a stable Lux project-space location before any compute stage.
2. QoS and per-QoS limits on Lux (node cap, walltime, job count) must be read from `sacctmgr`; only `normal` was seen.
3. Whether the lux-tuned QE build supports everything this input needs at 1,024 atoms (PAW at 650 Ry, memory per GPU, `wfcinit` time, npool > 1 across nodes); only 128-atom single-node runs are measured.
4. Walltime beyond 24 h: covered by the checkpoint segments only with `QE_CHECKPOINT=1` (opt-in, untested; resubmit on exit 75); every resubmission still needs approval.
5. SCF stability of the 1,024-atom alloy (beta 0.1/ndim 12 is carried over from 128-atom BCC frames; magnetism of Cr-rich regions is untested; the campaign assumes non-magnetic).
6. Python environment for stage 8 and for `MATSIM_PY`.
7. SPECTRA-PKA data and OpenMC toolchain on Lux.

## Extension (PR #50): MLIP property, alloy, finite-temperature, cascade and KMC stages

Status 2026-12-04: **scripts and configs only; none of these stages has been run** except `properties plan` for W, Hf and the six-element alloy
(validation only, no model calls). All use the HydraGNN branch-7 (OMat24) path exactly as the engine example configures it
(max_neighbours 80, spin 1.0, `MATSIM_HYDRAGNN_LOGDIR`/`MATSIM_HYDRAGNN_CHECKPOINT`). Since 2026-12-06 every stage passes its rendered config
through `use_campaign_model` (`stages/_common.sh` -> `stages/apply_mlip_model.py`): the pretrained model gets spin 1.0 in every stage
(before, mlip_qualification, host_properties and alloy_sro_mc ran at the engine default without spin, while cascades and defects used
1.0, so the earlier qualification does not hold for the spin-1.0 runs); a fine-tuned model (`finetune` stage, `newhead.json`) is applied with its own
head, and a magnetic one gets per-element `magnetic_moments` from the fine-tune `eval-crystals.txt` (the DFT moments) or
`MATSIM_MLIP_MAGNETIC_MOMENTS`; exit 9 if a magnetic model has no moment. The engine pin (d48ea6a5; 446a375b before) contains the kinetics PR (#128-#150). DFT is enabled again (2026-12-04), but these stages do not use it: every barrier or energy here is MLIP-grade evidence.

Prerequisite (other workstream, not implemented here): `mlip_readiness` (weights, capabilities, element coverage). The former
`silu_model` prerequisite is now the `finetune` stage.

| Stage | Script | Default | Notes |
|---|---|---|---|
| finetune | `stages/finetune.sh` | plan; `BUILD=1` builds the training set (CPU) | Engine protocol section 4. `FT_ROUNDS` = the collected 4x4x4 label round directories (exit 3 while any has no `labelled.extxyz` + `manifest.json`: a round still labelling is never used). `finetune_training_set.py build --moment-head` -> `<dest>/data` (with `eval-crystals.txt`, the DFT magnetic moments). Prints the training command, never submits: `deployments/lux/jobs/job-hydragnn-formation-ft-lux.sh` (1 node, 4 h; `FT_DRY_RUN=1` first; owner rule 2026-12-06: the moment-size-head variant, magnetic 2, plus its control 0; variant 1 refused), `FT_READOUT=node_sum`, variants `mag:<sw>:2 ctl:<sw>:0`. The control starts from `FT_CONTROL_INIT`: by default `FT_INIT` when it has no moment inputs (round 1: branch-7), else the sibling `model-ctl` of a fine-tuned `FT_INIT`; a magnetic control initializer is refused, and exit 6 while the pinned engine job lacks `FT_CONTROL_INIT` (ORNL/matsim-agents#155). `FT_STRESS_WEIGHT` defaults to 1.0, the unit weight of the engine fine-tuner's normalised loss (as for energy and forces). Writes `handoff.env` for mlip_qualification; the job's own eval is a screen, not the gate. |
| mlip_qualification | `stages/mlip_qualification.sh` | plan (prints the commands); `RUN=1` evaluates on CPU (fp64) | Required before host_properties, alloy_sro_mc, cascades and defect_neb_mlip. Engine `mlip_physics_eval.py` against `pbe.yaml`, then `mlip_qualification_gate.py` with the engine limits in `benchmarks/refractory_physics/gate.yaml`: a within 1%; B, C11, C12 within 15%; C44 within 20%; α(300 K) within 25%; phonons stable and linear; B_Voigt consistent with B_EOS; Cr gated on its NM lattice constant only; a magnetic model (finetune) is gated with `gate-magnetic.yaml` plus Cr AFM, its moment taken from the fine-tune training set (`CR_AFM_MOMENT` overrides). `MATSIM_HYDRAGNN_GATE=1` adds the extensivity gate. Exits 1 when the model does not qualify, and 3 when the engine checkout predates the gate. With `MATSIM_HYDRAGNN_GATE=1` (and `MATSIM_HYDRAGNN_CHECKPOINT`, `MATSIM_HYDRAGNN_TEST_SPLIT` for the held-out errors) it also runs the extensivity gate per crystal and writes `model-qualification.json` via the engine `mlip_qualify.py`: every check plus the SHA-256 of the model files. host_properties, alloy_sro_mc, cascades, cascade_tde and defect_neb_mlip call `require_qualified_model` (_common.sh) in RUN/DISPATCH mode and exit 8 unless that record passed for exactly the model in use; there is no skip switch. The gate is in `engine.commit` (d48ea6a5; present since 446a375b); with a magnetic model the extensivity gate gets each crystal's magnetic state as `--magnetic` (#149), Cr AFM as in the physics eval. |
| cascade_tde | `stages/cascade_tde.sh` | plan; `RUN=1` evaluates | Threshold displacement energy of the qualified model with the cascades' ZBL repulsion (`short_range: zbl` is already in `config/cascade-mlip-lux.yaml`), per direction, against an 80-120 eV window for W. Required before cascades. |
| md_thermal_expansion | `stages/md_thermal_expansion.sh` | plan; `RUN=1` evaluates | NPT lattice constant vs T for the qualified model; `alpha_L` against the QHA value (`QHA_ALPHA`, same T range). Classical MD: compare above the Debye temperature only. |
| ood_committee | `stages/ood_committee.sh` | plan; `RUN=1` evaluates | Frames where several model variants disagree beyond `COMMITTEE_ENERGY_TOL`/`COMMITTEE_FORCE_TOL` (no defaults: choose them from the spread on held-out frames). Exit 1 when any frame is flagged. |
| dft_validation | `stages/dft_validation.sh` | prepare-only; needs `resources.dft.enabled` | Cr AFM vs NM, and mixing/defect/collision validation sets, labelled at the campaign cutoff (180/2160 Ry, the same as Max's branch and the AL labelling). The former 80/960 vs 100/1200 Ry cutoff check was removed on Max's branch with his cutoff decision. Builds inputs; QE labelling is manual and a few node-hours. These are validation data, not training data. |
| host_properties | `stages/host_properties.sh` | `properties plan` per element | W, Ta, Cr, V, Hf, Mo; E(V), phonons/QHA, surfaces, GSF, GB, dumbbell diffusion. `RUN=1` needs a GPU allocation. W checked by `check_w_literature.py` (reports "NOT FOUND" rather than passing). Hf bcc is dynamically unstable and Cr is magnetic: expect flagged results. |
| alloy_sro_mc | `stages/alloy_sro_mc.sh` | plan | Six-species two-shell pair model + lattice MC (8x8x8, Warren-Cowley SRO). Pair cluster expansion only (no multi-body terms); see the guards list below. |
| finite_temperature | `stages/finite_temperature.sh` | needs upstream outputs (exit 3) | `assemble_ft_bundle.py` builds the v1 bundle from equilibrium/phonons/alloy outputs. Alloy entries have no vibrational term. |
| cascades | `stages/cascades.sh` | preview (`run`, no dispatch) | **Exploratory**: unqualified MLIP, NVE energy drift. ZBL joined, justification recorded in the config. Needs a PKA spectrum from `pka_spectra`. The model identity (`potential.checkpoint`) is the engine `model_identifier()` of the model applied. Adds the engine `cascade_sources` block (per-bin vacancy/interstitial yields in report.json) once `config/kinetics-sources-lux.yaml [cascade_sources]` is complete; else a NOTE. Exit 5 if the block is set but the spectrum is unlabelled with several isotope entries per element (the elastic `pka-spectrum.json` is: W 9, Hf 14, ...), because the engine refuses that only after the ensemble has run. Per-bin yields need the labelled spectrum on the `reaction_products` channel: `radiation/pka-spectrum-cascade.json` (written by `pka_spectra`; the non-yield entries, emitted H/He and non-host daughters, have zero rate: 0.09% of the PKA rate), accepted only by engines with `kinetics write-yields` (engine #150, in the pin d48ea6a5). The default spectrum is chosen by that probe: `radiation/pka-spectrum-cascade.json` if the engine has `write-yields`, else `radiation/pka-spectrum.json`; `CASCADE_SPECTRUM_FILE` overrides it. |
| kinetics_sources | `stages/kinetics_sources.sh` | runs (CPU, seconds) | Engine `kinetics build-sources` (#140): cluster source terms from the reaction-labelled spectrum (`radiation/pka-spectrum-reaction.json`) and the cascade yields, written by engine `kinetics write-yields` with the identity of the spectrum the cascades sampled (`CASCADE_SPECTRUM`, default `radiation/pka-spectrum-cascade.json`; its yield identity equals the reaction file's). Exit 5 lists the unset decisions in `config/kinetics-sources-lux.yaml [build_sources]` and the light-ion and non-host-daughter species of the spectrum that need a mapping; exit 6 when the engine has no `write-yields` (before #150; the pin has it); exit 3 until a cascade report exists. |
| cluster_dynamics | `stages/cluster_dynamics.sh` | `--validate`; `SOLVE=1` solves (CPU) | Engine `kinetics cluster-dynamics` (#139) on `kmc/network.json` plus the kinetics_sources terms (merged by state key; a term for an undeclared state is refused). **Exploratory**, never qualified. Exit 5 lists the unset decisions in `config/cluster-dynamics-lux.yaml` (temperature, volume, state_map, sinks, initial populations, output times; mobilities and reactions need evidence refs); exit 3 without the network. |
| defect_catalog | `stages/defect_catalog.sh` | `defects catalog plan` + `generate` (CPU, written under /tmp then copied; `RELAX=1` adds the HydraGNN `--relax`, approval) | 180 entries on 128 W sites (`catalog plan` at d48ea6a5; 168 without the 12 bubbles): vacancy clusters, voids, SIA dumbbells/sites/crowdion/clusters, loops, V-I pairs, solute-vacancy/SIA/pair/cluster complexes (Ta, Cr, V, Hf, Mo), Re/Os transmutation, He/H gas complexes (counts from `catalog plan` on the pinned engine, 2026-12-07). Formation energies of non-host species stay null until `chemical_potentials_eV` is supplied. |
| defect_neb_mlip | `stages/defect_neb_mlip.sh` | `neb mlip` dry run: builds and validates every transition (16: vacancy, divacancies, solute-vacancy exchange for all 7 solutes incl. Re/Os, He/H-vacancy hops, dumbbell rotations); `DISPATCH=1` runs them (GPU, approval) | Endpoints referenced by catalog label; dumbbell atom_ids are taken from the structure (closest pair). MLIP-grade barriers only. Exit 3 without a catalog. |
| kmc | `stages/kmc.sh` | exit 3 until NEB results exist | `kinetics build-network` -> `validate` -> `kmc`. `initial_state` is resolved from `manifest.json` to an `entry_id` (`KMC_INITIAL_ENTRY` = label or id, default V1). Attempt frequency 1e13 Hz is an assumption recorded by the engine; `require: exploratory`. |

These three stages use the engine kinetics/defect-catalog PR (ORNL/matsim-agents#128), included in `engine.commit` (d48ea6a5; since 446a375b, since c9eb686a, which contains #128, #132 reference chemical potentials, #133 TST prefactors and #134 cluster expansion). As a safety guard they still exit 6 if the engine checkout lacks the real subcommands (`defects catalog`, `neb mlip`, `kinetics kmc|build-network|validate`, probed with `--help`), e.g. an older checkout run with `ENGINE_PIN_CHECK=skip`.

Guards and checks added after review:
- Every new stage calls `require_engine_pin` (`stages/_common.sh`): exit 7 unless the engine checkout is at `engine.commit`; a descendant
  passes with a warning; `ENGINE_PIN_CHECK=skip` overrides loudly. It also checks that `MATSIM_PY` imports `matsim_agents` from that checkout.
- `check_w_literature.py` and `assemble_ft_bundle.py` read the engine's real files (`equilibrium.json`, `surface_110.json`, `stacking_fault_gsf_110_111.json`,
  `grain_boundary_sigma5_310.json`, `phonons.json`, `diffusion_dumbbell.json`, `alloy.json`) with file:line citations; the engine files involved are identical at the pin.
- Stages declare `mlip_backend: hydragnn`, so the MACE container overlay is not required for them.
- **alloy_sro_mc model, stated precisely:** a two-shell *pair* cluster expansion (engine `PairModel`, ridge fit, leave-one-out validated). Multi-body
  (triplet and higher) terms are absent. `check_alloy_fit.py` compares the fit's LOO RMS with `max_loo_meV_atom` (5 meV/atom) and writes
  `alloy-qualification.json`; above the threshold (or with engine fit problems) the MC is flagged UNQUALIFIED. It qualifies the pair-model class only.
- **Engine follow-up (not done):** a general cluster expansion (multi-body clusters, symmetry-reduced basis, cross-validated selection) is missing at the pin.

Cost: planning is CPU/login only. `RUN=1` of host_properties is dominated by diffusion MD (93,000 steps per element) and phonon force
calls; measure one element before the rest. Cascades at 1,024 atoms with an MLIP are expensive; run the preview first.

### New engine features available at the pin (not yet staged)

- `defect_catalog` now sets `relax.references: auto` with `gas_references {He: atom, H: molecule}` (engine #132), so non-host formation energies are computed under `--relax`. Gas references are indicative only for an MLIP.
- `kmc` accepts `VIBRATIONS_FILE` (engine #133): per-`transition_id` `frequencies_min_THz` and `frequencies_saddle_THz` give Vineyard prefactors. Without it the assumed 1e13 Hz attempt frequency is used and recorded as an assumption. Nothing in the campaign produces this file yet.
- `matsim-agents alloy-ce run` (#134) exists at the pin but has no Studio stage. `alloy_sro_mc` still uses the pair-only model. (`kinetics cluster-dynamics` and `build-sources` are staged since 2026-12-06.)


### Phase stability, bubbles and transmutation timeline (engine PR #164, in `engine.commit` d48ea6a5)

| Stage | Script | Default / switch | What it does |
|---|---|---|---|
| competing_phases | `stages/competing_phases.sh` | plan (builds the 128-site target, relaxes nothing); `RUN=1` relaxes on a GPU (approval) | Alloy hull against unary bcc/fcc/hcp and Laves C14/C15, A15, sigma; Re/Os-doped variants. Report read by `classification_inputs.py` (phase_stability) |
| transmutation_timeline | `stages/transmutation_timeline.sh` | exit 3 until `INVENTORY_JSON`, `SPECTRUM_KIND`, `TIMELINE_CITATION` are set; `WRITE_DEPLETION=1` writes the depletion input | Re/Os/Ta/Hf/H/He atoms versus irradiation time from a stored OpenMC inventory (several steps); OpenMC is not run |
| defect_catalog | `stages/defect_catalog.sh` | unchanged | He/H bubbles (9 and 15 vacancies, 0.5/1/2 gas atoms per vacancy): +12 entries (engine #164, in the pin; the stage no longer drops the block) |

Both new stages exit 6 on an engine checkout without engine PR #164; `engine.commit` (d48ea6a5) contains it (446a375b did not), so the engine side exists. They still cannot run here: competing_phases `RUN=1` needs a qualified model (plan mode works), and transmutation_timeline needs `INVENTORY_JSON`, `SPECTRUM_KIND` and `TIMELINE_CITATION` (declared `blocked:` in campaign.yaml until they are decided). The defect catalog's `bubbles:` block is rejected by an engine
without #164; the d48ea6a5 engine accepts it, so `stages/defect_catalog.sh` uses the config as shipped (the pre-#164 fallback that dropped the block was removed 2026-12-07). Why BCC, and the risks these stages begin to screen: [bcc-justification.md](bcc-justification.md).

## Known limits of the MLIP results

- Finite temperature in host_properties is quasi-harmonic (QHA) only; no anharmonic or electronic free energy. `md_thermal_expansion` compares the model's NPT expansion with its QHA value; it has not been run on the real model.
- Kinetics (vacancy/dumbbell barriers) are MLIP NEB with no DFT NEB benchmark; the jump positions in `dft_validation` are single points, not barriers.
- The PKA neutron spectrum is illustrative, not a design-basis spectrum. The cascades stage now writes `cascades/provenance.json` (spectrum and config SHA-256, engine commit, model hash, `spectrum_unvalidated`) and warns while the spectrum is unvalidated; replacing it needs a real transport result (`NEUTRON_SPECTRUM_FILE`), which this campaign does not have.
- Thresholds in `gate.yaml` and the engine `gate_thresholds.yaml` (held-out errors) are proposed defaults, not validated limits.
