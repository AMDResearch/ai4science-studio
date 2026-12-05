# Lux multi-rank pw.x: launch settings that fix the slowdown (2026-12-04)

Phosphorene f0000 (reference E = -55.97473767 Ry), one node unless stated, account csc709. Every finished run reproduced
the reference energy in 11 SCF iterations. Raw outputs: `/lustre/orion/csc709/scratch/ashwinaji/qe-robin-module-test-2026-12-03/`
and `.../qe-isolate-2026-12-03/` (ven136 Lustre was degraded that day).

## Recipe
```bash
export OMP_NUM_THREADS=1            # and leave OMP_PLACES / OMP_PROC_BIND UNSET
export OMPI_MCA_coll_ucc_enable=0   # required for 16 ranks on one node
export OMP_TARGET_OFFLOAD=MANDATORY
export LIBOMPTARGET_AMDGPU_MAX_ASYNC_COPY_BYTES=0 HSA_XNACK=0   # as in Robin Knauer's module
srun --mpi=pmix --cpu-bind=none ...   # one GPU per rank: ROCR_VISIBLE_DEVICES=$SLURM_LOCALID (setup/lux-gpu-bind.sh)
```
Multi-node: same, plus `UCX_IB_GPU_DIRECT_RDMA=no` as in Robin's module help (alone it does not fix the hang; whether it is needed is untested).

## Smoke test of Robin Knauer's module (`qe/develop_omp5_76omp-rocm7.14.0-shared`)
| Case | Shape | PWSCF wall | GPUs busy (rocm-smi) | Result |
|---|---|---|---|---|
| 1 | 1 GPU, 1 rank | 14.2 s | GPU0 97% | pass |
| 2 | 1 GPU, 4 ranks, npool 4 | 12.4 s | GPU0 98% | pass |
| 3 | 4 GPUs, 16 ranks, npool 16, module env only | hung (UCX/UCC errors, 0 SCF iterations) | idle | fail, 2 nodes tried |
| 3b | case 3 + `OMPI_MCA_coll_ucc_enable=0`, `UCX_IB_GPU_DIRECT_RDMA=no` | 8.5 s | GPU0-3 86-93% | pass |
| 4 | 2 nodes, 16 ranks, `srun --mpi=pmix` + multi-node env | 8.4 s | node 1 only sampled | pass |
| 5 | control: lux-tuned `pw.x`, 1 GPU, 4 ranks | 10.0 s | GPU0 99% | pass |

## Isolation (one change at a time)
| Case | Change | PWSCF wall | Result |
|---|---|---|---|
| A0 | baseline, 1 GPU x 4 ranks (`taskset`, `OMP_NUM_THREADS=1`) | 8.7 s | pass |
| B0 | baseline, 4 GPUs x 16 ranks, both MPI vars | 8.1 s | pass |
| 1 | B, only `OMPI_MCA_coll_ucc_enable=0` | 11.4 / 8.7 s | pass 2/2 |
| 2 | B, only `UCX_IB_GPU_DIRECT_RDMA=no` | none | hang 2/2 |
| 3 | A, no `taskset` | 10.4 s | pass |
| 4 / 4c | A, `OMP_PLACES=cores`, `OMP_PROC_BIND=close` / `spread` | 76.6 / 77.6 s | 9x slow |
| 4b | A, `OMP_NUM_THREADS` unset | 107 s | 12x slow |
| 5 | A via `mpirun --bind-to none` | 9.2 s | pass |
| 6 | A, `LIBOMPTARGET_AMDGPU_MAX_ASYNC_COPY_BYTES` unset | 8.9 / 11.2 s | pass (energy unchanged) |

Not determined: why this started after 2026-11-20/23; 8 ranks on 8 GPUs and multi-node with the lux-tuned module;
larger cells; `UCX_IB_GPU_DIRECT_RDMA=no` on its own merits. In a login shell `coll_ucc_enable` reads 0 (OLCF site file
`/sw/lux/mpi_tuning/openmpi/native/openmpi-mca-params.conf`), but jobs with Robin's module ran with UCC active.

## First real W-alloy 128-atom runs (2026-12-04, account csc709, Robin's module, 1 rank per GPU)

BCC W80Ta16Cr8V12Hf4Mo8, 1,756 electrons, 100/1200 Ry, meshes from `qe_kpoint_convergence.py prepare`. Four more launch lessons came out of the
first job; none showed up in the phosphorene smoke tests above, because those cells are tiny.

| Problem | Symptom | Fix (now in `campaigns/w-alloy-lux/deployments-lux/`) |
|---|---|---|
| `lux_resolve_pw_bin` looked for `QE76_ROOT`, which no QE module sets | job exits at once: `pw.x not found` | fall back to `command -v pw.x` |
| `UCX_IB_GPU_DIRECT_RDMA=y` is exported by the `ucx/1.22.0` module itself | 8 ranks, 1 node, die before SCF iteration 1: `UCX ERROR ibv_reg_mr ... (rocm) ... Input/output error` (lux009, twice) | export `UCX_IB_GPU_DIRECT_RDMA=no` unconditionally after the module load (a `${VAR:-no}` default never applies) |
| `-npool 1` on 8 ranks (R&G split over all ranks) | GPUs 0% busy, ranks at 100% CPU in MPI FFT scatter / host allreduce; wfcinit 24 min, SCF iteration 1 still running after 9 min (cancelled) | `npool` = number of ranks, as in every validated case: wfcinit 139 s, 30-45 s per SCF iteration, 8 GPUs 50-99% busy |
| Slurm step memory: `ConstrainRAMSpace=yes`, 24062M per CPU, `-c 1` x 8 ranks | `Detected 1 oom_kill event` with npool 8 (ranks reach 23-28 GB RSS); `sbatch --exclusive` does not lift it, `#SBATCH --mem=0` failed at submission ("Unspecified error") | `srun --mem=0` on the pw.x step |

`pw.out` is block-buffered when redirected, so the force list stops mid-way and the file can look frozen for 30+ min while forces and the PAW stress run
(host BLIS zgemm at `OMP_NUM_THREADS=1`; about 37 min after SCF convergence for k4). Check `squeue`, `gdb -p <pid> -batch -ex bt` and rocm-smi, not the file tail.
Results: k4 1 node 65 min, k6 3 nodes (npool 24) 73 min; both `convergence has been achieved` and `JOB DONE`, srun exit 0 (no 134).

## OMP threads for the W-alloy 128-atom case (2026-12-04, account csc709, k4, 1 node, 8 ranks, npool 8)

The `OMP_NUM_THREADS=1` recipe above remains valid and is the right setting for small cases (phosphorene-size). For the 128-atom W-alloy cell most of the wall
time was host-side (force/stress tail, calbec, sum_band, wfcinit), and threads help there. Launch: `srun -c <threads> --cpu-bind=cores`, `OMP_PLACES` and
`OMP_PROC_BIND` UNSET, everything else as in the recipe.

| | baseline 459533 (OMP 1, `--cpu-bind=none`) | OMP 8: 461641 | OMP 16: 461642 |
|---|---|---|---|
| PWSCF wall | 65 min | 28m19s | 26m34s |
| SCF (`electrons`) wall | 1511 s | 1025 s | 1024 s |
| host tail (forces + PAW stress) | 2233 s (37 min) | 576 s | 474 s |
| iterations / energy / forces / pressure | 42 / -82705.56319989 Ry / reference / 23.80 kbar | identical | identical |
| step MaxRSS per rank | 57.8 GB | 57.9 GB | 57.9 GB |

- Speedup 2.3x (8 threads) and 2.5x (16 threads); 16 vs 8 is only 6 % overall (18 % on the tail, 0 % on the SCF, which is bounded by the GPUs). GPUs stayed busy in the SCF and idle in the tail, as before.
- Binding: with `--cpu-bind=none` every rank's mask is the whole step allocation, so the threads of all ranks float over the same CPUs; use `--cpu-bind=cores` for threads > 1.
  Binding was not verified directly (no `taskset`), and `cores` vs `none` at the same thread count was not compared. `lux_srun_pw` now takes `SRUN_CPU_BIND` (default `cores` for threads > 1, `none` for 1).
- Each configuration ran once; run-to-run timing variance is untested. Not validated for the 1,024-atom cell or for other cases.
- Tracked default: `lux_srun_pw` uses `OMP_NUM_THREADS = floor(cores_per_node / RANKS_PER_NODE)` capped at 16 (16 at 8 ranks per node); export `OMP_NUM_THREADS=1` for phosphorene-size cases.
