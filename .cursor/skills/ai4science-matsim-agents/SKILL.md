---
name: ai4science-matsim-agents
description: Applies to matsim-agents recipes (LLM-guided crystal discovery, E3-MLIP and E3-QE/MACE active learning on OLCF Lux) under material_science/models/matsim-agents/. Use before running or debugging E3-QE on Lux.
---

# matsim-agents / E3-QE on Lux

## Scope

`material_science/models/matsim-agents/` is Studio's launchpad for the upstream engine
[`ORNL/matsim-agents`](https://github.com/ORNL/matsim-agents). The Lux E3-QE port lives in the fork branch
`feature/e3-qe-lux-handoff` (base `feature/lux-qe-preset`). Research/engineering use only.

## Read first

1. [`recipes/e3-qe-lux/TAKEOVER.md`](../../../material_science/models/matsim-agents/recipes/e3-qe-lux/TAKEOVER.md) - goal, pins, launch conventions, safety rules.
2. [`recipes/e3-qe-lux/KNOWLEDGE-BASE.md`](../../../material_science/models/matsim-agents/recipes/e3-qe-lux/KNOWLEDGE-BASE.md) - what works, open issues.
3. Condensed landmines: [reference/e3-qe-lux.md](reference/e3-qe-lux.md).

## Hard rules

- No real AL run or SLURM submission without explicit user approval; dry-run (`check`, `make check`) first.
- Never print secrets (LLM key, relay token). Accounts go on the command line, not in committed files.
- QE success comes from `pw.out` (`convergence has been achieved` + `JOB DONE`), not exit code (Lux exits 134).
- Multi-rank `pw.x`: `OMP_NUM_THREADS=1`, unset `OMP_PLACES`/`OMP_PROC_BIND`, `OMPI_MCA_coll_ucc_enable=0`, `srun --mpi=pmix`, one GPU per rank (`qe-gpu-bind` is a no-op). See reference/e3-qe-lux.md.
- Lustre is degraded: no recursive `find`, use timeouts.

Commands: `/run-campaign <name>` (generic: reads `campaigns/<name>/campaign.yaml` + `sites/<site>.yaml`, verifies the engine pin with `tools/hpc/campaign_launch.sh`, preflight, dry run, approval gate; see `docs/campaign-layering.md`) and `/run-matsim-e3-qe-lux` (E3-QE shortcut). Shared ROCm/Apptainer patterns: [ai4science-studio/reference/rocm.md](../ai4science-studio/reference/rocm.md).

Missing SIF: the launcher prints an `apptainer pull` of the image named in `sites/<site>.yaml` (`containers.image`, public `rocm/pytorch` 7.14.1; fallback 7.2.2 only if the pull fails). Pull on a login node after asking; never during a dry run. The MACE overlay is only needed when an active stage uses `mlip`/`cpu-mlip`.

LLM binding: `llm.default` in the campaign (muse-spark for the owner) is overridden at run time by `MATSIM_LLM_BINDING` (`muse-spark`, `ml4`, `claude-haiku-amazon`, `claude-opus-amazon`, `custom`). Keys follow the binding: `IGNITE_TOKEN` (muse-spark, ml4: Ignite direct URL, reachable from compute nodes per the owner 2026-12-15), `AMSC_TOKEN` (claude-*-amazon, AmSC gateway), each also as a file via `<KEY ENV>_FILE`; the old login1 proxy is no longer the default. `custom` = your own OpenAI-compatible endpoint: `MATSIM_LLM_BINDING=custom MATSIM_LLM_BASE_URL=<url>/v1 MATSIM_LLM_MODEL=<id> MATSIM_VLLM_KEY_FILE=<file>`. Preflight one-token tests use the active binding's rendered env, never a hardcoded URL.
