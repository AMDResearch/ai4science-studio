# E3-QE on Lux: condensed landmines

Detail and citations: `material_science/models/matsim-agents/recipes/e3-qe-lux/KNOWLEDGE-BASE.md`.

## QE on Lux
- `qe-gpu-bind` in the shared QE tree was replaced 2026-11-20 by a 22-byte no-op; guard with `wc -c`.
- Multi-rank `pw.x` slowdown (1 rank 17-23 s, 4 ranks 72 s, 8 ranks >780 s) was caused by `OMP_PLACES`/`OMP_PROC_BIND` (or unset
  `OMP_NUM_THREADS`): 4 ranks 77-107 s vs 8.7 s with `OMP_NUM_THREADS=1` and both unset. 16 ranks on one node also needs
  `OMPI_MCA_coll_ucc_enable=0` (UCC hang). Launch with `srun --mpi=pmix`, one GPU per rank. Details: `QE-LAUNCH-FIX.md`.
- Open MPI 5.0.10 is a debug build; exit 134 after `JOB DONE` is normal. Parse `pw.out`.
- Health gate: phosphorene frame, ~17 s, energy about -55.9747 Ry, no `UCX ERROR`.

## Driver / placement
- Container needs host `srun`, `scontrol`, `/usr/lib64/slurm`, `/run/munge`; otherwise placement sees `slurm-node-0`.
- `dft` pool `max_concurrent` <= one-node job groups (8 nodes -> 8).
- `MACE_ARTIFACT_DIR` must contain `mace/maceomat0mediummodel` (sha256 d4b14be9...). `MATSIM_E3_GPUS_PER_NODE=8` (default 4).
- LLM from compute nodes: the site binding `muse-spark` (Ignite direct URL, key `IGNITE_TOKEN`; owner-confirmed reachable from compute nodes 2026-12-15; the older `http://login1:18181/v1` proxy needs `MATSIM_LLM_BINDING=custom` + `MATSIM_VLLM_API_KEY`); `scientific-objectives-lux.yaml`.
- `ScientificCapacityError` (group capacity exceeded): inspect the action catalog; the pilot re-draw is spent.

## Science
- Gates: energy 0.1 eV/atom, force MAE 0.02 eV/A. Light materials qualify; LiFePO4 and FCC Cantor do not.
- Phosphorene k-mesh: production spacing 0.07 1/A in-plane (Max's 7x5x1 is not converged; the pilot keeps 7x5x1 for workflow verification only).
- FCC SCF: conv_thr 1e-3, beta 0.05-0.1, ndim 20, `diago_full_acc`. LiFePO4: floor ~3e-4 Ry; Hubbard state selection untried.
- Cutoff x1.2 costs ~15%; raise only for magnetic systems if forces plateau (follow-ups blocked by the QE slowdown).
- After any k-mesh/cutoff/SCF change regenerate manifests/signatures once.

## Studio drivers vs the engine pin
- Engine APIs moved (pins d4bcb6e and later): `campaign.registry` -> `workflows.candidate_registry`; `discovery.composition` -> `core.composition`;
  `discovery.seeds` -> `science.structures.seed_structures`; `discovery.stability` -> `science.thermodynamics.stability`.
- `RelaxStructureInput` takes a nested `mlip={"backend": "mace", "family": ..., "model": ..., "device": ...}`; the flat `mlip_backend`/`mace_*`/`mlp_device` fields fail validation. `family: checkpoint` validates that `model` is an existing file, so build the input only after the path is filled in.
- After a pin bump, import-test every driver a campaign runs (`python -c "import <driver>"` with the engine on `PYTHONPATH`), not just the stage scripts.
- Do not hard-code LLM `--model` choices: accept the id from the active binding (`MATSIM_LLM_MODEL`; `custom` bindings use arbitrary ids).
- Scripts that `srun` from an salloc on the login node (e3-mlip-lux) need `mode: login` in campaign.yaml: under the `compute: true` default of sbatch, Slurm spools the script (breaking `BASH_SOURCE` paths) and the LLM calls would run on a compute node.
