# W-alloy campaign: Frontier to Lux adaptation note

Source: [w-alloy-first-test.md](w-alloy-first-test.md) and the Frontier files it names. Target: OLCF Lux
(MI355X, 8 GPUs and 128 CPUs per node, Slurm, Lmod, Apptainer). Everything below is a port of scripts and
configuration; no job was submitted and no `pw.x`, pytest or validate command was run in preparing it.

## Frontier-specific items and their Lux replacement

| # | Frontier item (where) | Lux replacement | Status |
| --- | --- | --- | --- |
| 1 | Account `LRN110` (guide sbatch lines, `campaign.yaml` `slurm.account`) | `csc709` (default) or `ven136`, always `-A` on the sbatch command line (`campaign-lux.yaml` carries `csc709` as metadata only) | Done |
| 2 | QoS `debug` (2 h, 1 job per user; guide and `campaign.yaml`) | No QoS is assumed. `sacctmgr` showed only `normal` for this user. Submit wrappers pass `-q` only if `QOS=` is set | Verify with `sacctmgr show qos` before every submit |
| 3 | Partition `batch`, 02:00:00 limit | Lux `sinfo` shows one partition, `batch`, 1-day limit, 504 nodes, `gpu:8`, 128 CPUs per node | Re-check |
| 4 | `PROJECT_ROOT` default of the Frontier shared checkout | Required env var; no default path | Done |
| 5 | `MATSIM_PSEUDO_DIR` = Frontier `lrn110` cache of pslibrary 1.0.0 PAW | Stage the same ten UPFs (W Ta Cr V Hf Mo Re Os H He) on the Lux project space with `setup/stage-pseudopotentials-lux.sh`; verify sha256 against `deployments/common/pseudopotentials/pslibrary-1.0.0-pbe-paw.yaml` (the checked-in manifest; no access to the Frontier copy is needed). The Lux SSSP selection already on disk is a different set (efficiency; e.g. Ta, V uspp) and is not interchangeable | Blocker until staged |
| 6 | `campaign.yaml` `qe.mixing_beta: 0.2` | `campaign-lux.yaml` uses 0.1; `mixing_ndim 12` and `electron_maxstep 150` are added by `apply_scf_overrides.py` (the pydantic `QEControls` has no field for them) | Done |
| 7 | pw.x path `external/quantum-espresso/install-gpu/bin/pw.x`, built by `build-qe-gpu-frontier.sh` with CCE patches (`qe-cce-orphaned-workshare`, `qe-cce-segfault-fix`, ICE retry loop) | Prebuilt module `qe/develop_omp5_76omp-lux-tuned`; `PW_BIN` from `QE76_ROOT` or env. None of the Frontier CCE patches or the build script apply | Done |
| 8 | Modules `cpe/24.11`, `Core/25.03`, `PrgEnv-cray`, `cce/18.0.1`, `craype-accel-amd-gfx90a`, `rocm/6.2.4`, `cray-fftw`; `module reset`; `LD_LIBRARY_PATH` with cray-mpich GTL | `rocm/7.2.4`, `amd-llvm/7.2.4`, `openmpi/5.0.10`, `ucx/1.22.0`, `ucc/1.8.0`, `qe/develop_omp5_76omp-lux-tuned` (as in the E3 Lux wrapper; overridable). No `module reset`, no PrgEnv | Check `module avail` |
| 9 | `MPICH_GPU_SUPPORT_ENABLED=1`, `OMP_TARGET_OFFLOAD=MANDATORY` | Dropped / `DEFAULT`; Open MPI + UCX, GPU placement by `qe-gpu-bind` (`QE76_GPUS_PER_NODE=8`) | Done |
| 10 | `srun -c7 --threads-per-core=1 --cpu-bind=cores --gpus-per-node=8 --gpu-bind=closest pw.x` (7 threads: 56 usable cores / 8 GCDs of MI250X) | `srun -N n --ntasks-per-node=8 -c16 --cpu-bind=none --mpi=pmix qe-gpu-bind pw.x`; 16 = 128 CPUs / 8 GPUs (matches the planner's `cores_per_node // devices_per_node`) | Check "Threads" in the first pw.out |
| 11 | Ranks = nodes x 8 GCDs (MI250X has 2 GCDs per card, 4 cards) | 8 MI355X per node; same 8 ranks per node | Done |
| 12 | `NPOOL` default 16 for 4 nodes (k-conv) and 1 (1,024-atom) | 1,024-atom default = nodes/4: pools of 4 nodes (32 GPUs), default job 16 nodes (128 ranks, owner 2026-12-08), 4 pools of 3-4 k-points; at 180/2160 Ry one pool needs about 4.1 TB by estimate (44% of 4 nodes' HBM). 3x3x3 gives at most 14 irreducible k-points | Tuning unmeasured |
| 13 | k-conv sbatch: 4 nodes, 3 meshes in one job, debug 2 h | Removed 2026-12-05 with the `dft_128atom_test` stage: the k floor is the owner's decision | Removed |
| 14 | `set -e` + `srun` exit code as success (`qe_1024_job.sbatch`) and `rc == 0` test (`qe_kconv_job.sbatch`, since removed) | Lux exits 134 after a successful run, so both would report failure (the 1,024 script would abort before its `grep`). Replaced by `lux_pw_ok` on the whole `pw.out` | Critical; done |
| 15 | `XALT_EXECUTABLE_TRACKING=no` (guide step 1; torch import segfault at exit) | Not needed for pw.x. Keep it exported if a Python import crash at exit appears on Lux; XALT presence on Lux is unverified | Verify |
| 16 | `deployments/frontier/setup/install.sh` (HydraGNN rocm72 recipe, `.venv`) | No Lux installer exists. Input generation and `analyze` need only ase, numpy, pydantic and pyyaml (host Python, `MATSIM_PY`; an existing E3 host venv may serve; not verified). MLIP stages use the Apptainer ROCm image | Decide the env for stage 8 |
| 17 | `matsim-agents capabilities check` expects `MATSIM_QE_LAUNCHER` | Point it at the Lux step wrapper `_qe-step-lux.sh` (branch `feature/lux-qe-preset`) | After branch merge |
| 18 | `scontrol`, `srun` available on the node | Host binaries are NOT inside the Apptainer image. Job scripts here run `srun` on the host. For the AL driver in a container bind `srun`, `scontrol`, the Slurm library dir, `/run/munge`, set `SLURM_CONF` and `LD_LIBRARY_PATH` (pattern: the E3 pilot `ctr.sh` and `worker-python.sh`) | Documented in runbook, stage 8 |
| 19 | `build-openmc-frontier.sh`: Cray gcc-native 12, Cray HDF5 1.14.3.9, Cray MPICH libs, Python 3.11 | `build-openmc-lux.sh`: runs the engine's `deployments/lux/setup/build-openmc-lux.sh` (GCC 14.4.0, conda-forge serial HDF5 1.14, optional DAGMC); artifacts under `<engine>/.hpc-build/lux/` | Done (engine script validated on Lux) |
| 20 | `build-spectra-pka.sh` validated with gfortran 7.5 on Frontier only | `build-spectra-pka-lux.sh` wraps it under `.hpc-build/lux/`; compare smoke output with the Frontier record | Not yet built |
| 21 | TENDL `pkas.zip` cache under the Frontier `lrn110` project | Re-download on a Lux login node (`docs/external/spectra-pka.md` section on data) or copy from Frontier by Globus | Open |
| 22 | `run-active-learning-frontier.sh` (PrgEnv-gnu + rocm 7.2.0 venv, VASP step wrapper) | E3-QE Lux driver pattern: driver in the ROCm image (`ctr.sh`), QE steps from the driver through `_qe-step-lux.sh`, `MATSIM_E3_MLIP_WORKER_PYTHON`, LLM endpoint via env | Stage 8 |
| 23 | `-o %x-%j.out` relative logs (allowed) | Kept relative (`%x-%j.out/.err` in the submit directory) | Done |
| 24 | Guide statement "the 128-atom SCF has not converged": Frontier jobs segfaulted in `buiol_write_record` (CCE `WORKSHARE`) | A compiler-specific bug; the Lux build uses amd-llvm and was run on 128-atom BCC cells. Not expected on Lux, but 1,024-atom memory and startup time are untested | Watch `wfcinit` |

## Lessons carried over from the E3-QE work on Lux

- GPU `pw.x` has an SCF accuracy floor on large magnetic cells. E3 needed `mixing_beta 0.1` and `mixing_ndim 12` for 29 of 32
  BCC 128-atom frames (beta 0.3 diverged or stalled). FCC Cantor (magnetic) plateaued between 3e-4 and 1e-2 Ry.
  A loose `conv_thr` was accepted by the E3 owner for the pilot only; it is not a production label. This campaign keeps
  `conv_thr 1e-9` (owner decision 2026-12-06; non-magnetic first); do not loosen it silently, and record the final energy residual.
- k-meshes follow a constant reciprocal-space density, not a fixed mesh. The owner's floor (2026-12-05) is 6x6x6 on the 54-site
  cell (|b_i|/n_i <= 0.1105 2pi/A, n*L >= 57 A); the 1,024-atom 3x3x3 mesh is n*L = 76 A and stays.
- Cutoffs: 180/2160 Ry for every campaign calculation is the owner's decision of 2026-12-05, not conditional on a test run
  (engine #143-#145). The former 100/1200 Ry is retired; the former 51/650 Ry is diagnostic-only.
- Never use a tail of `pw.out` and never trust the exit code. Slurm `COMPLETED` is not success, and on Lux a success exits 134.
- (Superseded 2026-12-04: `qe-gpu-bind` is a no-op; `lux-gpu-bind.sh` sets `ROCR_VISIBLE_DEVICES` per rank. Old note: do not set `--gpu-bind` or an explicit device mask around `qe-gpu-bind`; it reads `QE76_GPUS_PER_NODE` and overwrites
  `ROCR_VISIBLE_DEVICES` itself.
- Keep MIOpen caches off NFS/Lustre (`/tmp/...`) for any MLIP stage.

## Code gaps found (not changed here)

- `QEControls` (`src/matsim_agents/workflows/full_supercell_campaign.py`) has no `mixing_ndim`, `electron_maxstep` or
  `disk_io`; handled by a post-generation override step. The campaign manifest's `input_sha256` refers to the unpatched file;
  the patched hash is in `pw.in.overrides.json` next to each input. A permanent fix would add these fields to `QEControls`.
- (No longer used by this campaign.) `scripts/qe_kpoint_convergence.py` `analyze` accepts a `pw.out` with `convergence has been achieved` only; it does not
  require `JOB DONE`. Use `launchers/check-pw-out.sh` first.
