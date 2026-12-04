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
