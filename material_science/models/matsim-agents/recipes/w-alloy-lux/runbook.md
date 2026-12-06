# W-alloy campaign on Lux: stage runbook

Companion to [w-alloy-first-test.md](w-alloy-first-test.md) (Frontier) and
[w-alloy-lux-adaptation.md](w-alloy-lux-adaptation.md). **Status: offline checks run, no compute submitted.** Do not start any stage with compute until the campaign
owner releases it.

> **Pinned to matsim-agents `origin/main` b09096cf (2026-12-04; offline results identical to 501f117, 2026-12-03).** The campaign moved after the first version of
> this runbook: cutoffs 100/1200 Ry (not 51/650), degauss 0.010 Ry (not 0.02), `conv_thr` 1e-9 (not 1e-6; the 2026-12-04 runs used 1e-7),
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
  **The campaign now uses 100/1200 Ry, which is about 2.8x the plane waves and 3.3x the density grid of the E3 50/360 Ry
  basis: multiply every row below by roughly 3-6. The rows are lower bounds, not estimates for the current inputs.**
- 1,024 atoms: 8x atoms, 14 irreducible k-points for the configured 3x3x3 mesh (27 points, time reversal only); per k-point cost grows as N^2.5 to N^3 (181x-512x), iterations 1.0-1.5x.
- No GPU memory, parallel-efficiency or startup (`wfcinit`) measurement exists for 1,024 atoms.

| Stage | Resource | Node-hours (low - high) | Note |
| --- | --- | --- | --- |
| 1-3 setup, offline checks, input generation | login node | 0 | CPU minutes |
| 4a k4 (36 k-points) | 1 node, npool 1 | 2 - 3.5 | 1.4 node-h at E3 BCC cost, x1.5-2.5 |
| 4a k6 (112 k-points) | 2 nodes, npool 2 (estimate) | 6 - 10 (estimate) | measured 2026-12-04: 3 nodes, npool 24, 73 min = 3.7 node-hours at `OMP_NUM_THREADS=1`, well under the estimate |
| 4a k8 (260 k-points) | 4 nodes, npool 4 | 15 - 24 | wall 4-6 h |
| 4a total | | about 23 - 38 | |
| 4b cutoff test, k4 at a higher cutoff pair than the configured 100/1200 Ry | 1 node | not estimated | extra over 4a; cutoffs are the open scientific item (100/1200 Ry is provisional, not shown converged) |
| 5a 3-iteration timing probe, 1,024 atoms | 8 nodes, 2 h cap | up to 16 | measures per-iteration time and memory |
| 5b one full 1,024-atom SCF | 8 nodes, npool 4 x 16 ranks | unknown (order 10^3 node-hours at `OMP_NUM_THREADS=1`; the old 80 - 600 estimate was wrong) | npool 8 x 8 ranks needs 338 GB/rank (no margin) and npool = ranks 2.6 TB/rank; npool 4 x 16 ranks fits memory (QE estimate 209.5 GB/rank, node ceiling about 330). 5a (34 min on 8 nodes at OMP=1) did not reach SCF iteration 1, so the 24 h limit is likely exceeded at OMP=1; wall time is pending a 16-thread probe (needs approval). npool is capped at 14 by the irreducible k-points. Expect a ~3.5 TB wavefunction `.save` on Lustre. Do not submit as configured |
| 5c 15 SCF inputs (5 structures x nonmagnetic, ferromagnetic, antiferromagnetic) | | 15 x the single-SCF cost | pristine nonmagnetic first; magnetic states only after the nonmagnetic one converges |
| 6 defect NEB (3 paths, relaxed endpoints) | | 10^3 - 10^5, very low confidence | every image is a 1,023-1,025-atom SCF; not plannable until 5a/5b exist |
| 7 SPECTRA-PKA, OpenMC | login / 1 CPU node | < 1 each | smoke scale |
| 8 higher-level stages | per E3 AL budget | not estimated | dispatch needs approval fields set |

Reference for stage 8 sizing: the E3 pilot allocation was 8 nodes x 8 GPUs for 64-structure rounds.

## Stage 0: preparation done in this branch

Files under `campaigns/w-alloy-lux/deployments-lux/`, `examples/fusion_bcc_1024/campaign-lux.yaml`, these docs. Nothing run.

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
replaced by `campaign-lux.yaml` where a path is given. These need no GPU. (They were NOT run while preparing this
branch.) The Frontier statement "`capabilities check` shows `dft qe missing`" is expected until the Lux step wrapper
is wired; the sbatch route below does not need it.

## Stage 3: 1,024-atom input generation (login node)

```bash
bash campaigns/w-alloy-lux/deployments-lux/launchers/prepare-walloy-lux.sh full runs/campaigns/wtacrvhfmo-1024-lux
```

Expect the guide's table on origin/main (501f117 and b09096cf): 18 entries (15 SCF in nonmagnetic, ferromagnetic and antiferromagnetic
states, 3 NEB), all PREPARED, with 1022-1025 atoms. Verified offline on Lux (see OFFLINE-CHECKS.md).
`INPUT_BLOCKED: missing pseudopotentials` means `MATSIM_PSEUDO_DIR` is wrong. The override step patches `pw.in` of the
fifteen SCF directories (every `*/pw.in` except `neb_*`) (beta 0.1, ndim 12, maxstep 200 at pin 446a375b; 150 before) and writes `pw.in.overrides.json`. Do not patch NEB endpoint inputs.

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

Copy `campaign-lux.yaml` to a variant with `ecutwfc_ry` and `ecutrho_ry` changed (for example 120/1440 Ry, or 80/960 Ry for the
cheaper side), run `CAMPAIGN=<variant> prepare-walloy-lux.sh kconv <other dir>` and run only `MESHES="4"`. Compare energy, forces
and stress with the 100/1200 k4 result. Add a Re/Os/H/He check (the Os header suggests 53.8 Ry wfc; this is below 100 Ry). Keep the two cutoff sets in separate output
directories; never mix labels.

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
extrapolated wall exceeds 24 h, plan a restart strategy first (`restart_mode`, `disk_io`) before submitting 5b.
Then, with the approved budget: `CALC_DIR=<...>/pristine_nonmagnetic NODES=<n> WALLTIME=<limit> submit-qe-1024-lux.sh`.
The script refuses a `pw.in` that is not a full-size cell and passes only on both success strings in the whole output.

## Stage 6: defect migration

Relax defect endpoints first (relaxations are many SCFs; see estimate), then `matsim-agents neb prepare|validate|inspect|resume`.
The NEB driver path on Lux needs a QE step launcher: use the Lux step wrapper from `feature/lux-qe-preset`
(`_qe-step-lux.sh`, which already fails loudly on non-contiguous GPU masks). Barriers from this chain are at most `unqualified`.

## Stage 7: radiation inputs

- SPECTRA-PKA: `MATSIM_AGENTS_REPO=<engine at pin> bash campaigns/w-alloy-lux/deployments-lux/setup/build-spectra-pka-lux.sh` (login node; delegates to the engine's builder; gfortran 14.4.0 is at `/sw/lux/gcc/14.4.0/bin`, not on PATH; built in ~14 s on 2026-12-04, ZR.indexes identical), obtain `pkas.zip` (adaptation item 21), then
  `matsim-agents external spectra-pka check|prepare|run -c examples/external/spectra-pka/campaign.yaml` (dry run unless `--execute`).
  Compare the smoke output with the Frontier record.
- OpenMC: **blocked as of 2026-12-04**: all Lux `hdf5/1.14.6` modules are parallel (MPI) builds and the shared builder sets `OPENMC_USE_MPI=off`, so CMake stops ("Parallel HDF5 was detected, but MPI was not enabled"). Needs a serial HDF5 prefix or an upstream MPI option; plus 3.4 GB ENDF/B-VIII.0 data (not fetched). Intended command once unblocked: `OPENMC_HDF5_ROOT=<serial hdf5> OPENMC_BASE_PYTHON=... bash campaigns/w-alloy-lux/deployments-lux/setup/build-openmc-lux.sh`, then
  `examples/external/openmc_activation.py`. Frontier needed a newer g++ than the system one; print and check the Lux compiler.
  A compute-node run has not been done on either machine.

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
4. Walltime beyond 24 h: if 5a says so, a restart strategy is required before 5b.
5. SCF stability of the 1,024-atom alloy (beta 0.1/ndim 12 is carried over from 128-atom BCC frames; magnetism of Cr-rich regions is untested; the campaign assumes non-magnetic).
6. Python environment for stage 8 and for `MATSIM_PY`.
7. SPECTRA-PKA data and OpenMC toolchain on Lux.
