#!/bin/bash
# One GPU per MPI rank on Lux: replaces the shared qe-gpu-bind, a 22-byte no-op since 2026-11-20.
# usage (under srun): lux-gpu-bind.sh <command> [args...]
GPUS="${GPUS_PER_NODE:-8}"
export ROCR_VISIBLE_DEVICES=$(( SLURM_LOCALID % GPUS ))
exec "$@"
