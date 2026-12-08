# w-alloy-lux: activation state (2026-12-07)

> Merge note (Max's w-alloy-lux-dft-off-spectra-fix tip 9e165ff, 2026-12-07): this document is Max's text. Where it differs from this branch, this branch wins: launch stack `lux_srun_pw` with `-npool` (OMP 16, `--cpu-bind=cores`); `QE_CHECKPOINT` default is 0 (opt-in, untested with our launch stack); `dft_128atom_test` is kept; `dft_1024_scf` is deferred and `blocked:` in campaign.yaml (not a prerequisite; the 5a probe and 5b budget are optional); the declared `blocked:` fields on finetune, ood_committee, transmutation_timeline, material_classification and dft_1024_scf are ours. See recipes/w-alloy-lux/README.md.

Nothing is dispatched. The campaign has no single activation switch: each costly stage is launched by hand from its own script, and the stages with `needs_approval` in [campaign.yaml](../campaign.yaml) wait for an owner decision. There is no `resume stage` command in this repo.

## What is decided

Physics settings are fixed in the configs (owner decisions 2026-12-05 to 2026-12-07):

| Item | Value |
| --- | --- |
| Cutoffs | 180 / 2160 Ry |
| k-points | 3x3x3 (1,024 sites), 6x6x6 (54 sites) |
| Smearing | `mv`, degauss 0.010 Ry |
| `conv_thr` | 1e-9 Ry |
| SCF profile | `hard-metal-conservative` (mixing_beta 0.1, mixing_ndim 12) |
| Fine-tune | `FT_STRESS_WEIGHT` 1.0; magnetic 2 (moment-size head) plus control 0; node_sum readout |
| MLIP | HydraGNN branch-7 (OMat24) only |
| Engine pin | `engine.commit` in campaign.yaml |

## What is open

See [APPROVAL_DECISIONS_REQUIRED.md](./APPROVAL_DECISIONS_REQUIRED.md) for the three open decisions (5a probe versus 5b budget with account and QoS; first AL cycle tier, temperature, labels and budget; which MLIP stages to approve after qualification). Per-stage detail and an approval record are in [APPROVAL_CHECKLIST_2026-12-06.md](./APPROVAL_CHECKLIST_2026-12-06.md).

## Gated stages and how each is launched

| Stage | Name | Launcher | Cost (runbook) |
| --- | --- | --- | --- |
| 8 | `dft_1024_scf` | `deployments-lux/launchers/submit-qe-1024-lux.sh` (prints; `SUBMIT=1` submits; accounts csc709, ven136, lrn130) | 5a probe up to 16 node-hours; one 1,024-atom SCF 190-1,440 node-hours (24-180 h wall, chained jobs by checkpoint exit 75) |
| 9 | `defect_migration` | `stages/defect_migration.sh` (prepare only: 16-atom proxy NEB inputs on the login node; the NEB energies are dispatched separately after approval) | preparation is CPU; NEB cost 10^3-10^5 node-hours, very low confidence (runbook) |
| 10 | `active_learning` | `stages/active_learning.sh` (`AL_*` variables per run) | not estimated; one run per (tier, temperature) |
| 11 | `finetune` | `stages/finetune.sh` (`FT_ROUNDS` required; `BUILD=1` builds the set; the training sbatch is printed, never submitted) | 1 node, about 4 h per job |
| 16 | `dft_validation` | `stages/dft_validation.sh` (prepare only; labelling is manual) | small QE validation sets, never training data |
| 14, 17, 18, 20, 21, 22, 25 | MLIP stages: `md_thermal_expansion`, `host_properties`, `alloy_sro_mc`, `alloy_elastic`, `cascades`, `competing_phases`, `defect_neb_mlip` | their scripts in `stages/` | per stage header; approve after qualification |

Stage numbers are positions in `campaign.yaml`. `material_classification` is stage 29 there (CPU, no approval); its script and the `stage_16_material_classification` key in `STAGE_EXECUTION_CONTROL.yaml` use an older numbering.

Stages 8 and 11 do not run automatically after their predecessors. Stage 9 needs stage 8's relaxed endpoints; stage 11 needs finished rounds with `labelled.extxyz`.

## Environment

Every stage script needs `MATSIM_AGENTS_REPO` and `MATSIM_PY` (or `MATSIM_CONTAINER=1` with `MATSIM_SIF`). `OUTPUT_DIR` defaults to `walloy-run-<date>` in the current directory. The engine pin is checked unless `ENGINE_PIN_CHECK=skip`.

## RUN_MODE

[config/STAGE_EXECUTION_CONTROL.yaml](../config/STAGE_EXECUTION_CONTROL.yaml) holds `RUN_MODE: plan`. Only `stages/material_classification.sh` reads it (environment, then `stage_16_material_classification.run_mode`, then the top-level `RUN_MODE`). Changing it does not start any other stage.

## Round 0 (finished or running, outside the gated stages)

Round-0 labels are the 54-site cell (2,270 frames) at 180 / 2160 Ry. Use finished round directories as `FT_ROUNDS`; a round still labelling has no `labelled.extxyz` and is refused with exit 3.
