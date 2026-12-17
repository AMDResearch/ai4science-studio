# w-alloy-lux: activation state (2026-12-07)

> Merge note (Max's w-alloy-lux-dft-off-spectra-fix tip 2eee9da, 2026-12-14): this document is Max's text. Where it differs from this branch, this branch wins: launch stack `lux_srun_pw` with `-npool` (OMP 16, `--cpu-bind=cores`, `lux-gpu-bind.sh`); QE inputs come only from `matsim-agents dft prepare` (the deployment copies `config/campaign-lux.yaml` and `config/application-lux.yaml` are deleted); `QE_CHECKPOINT` default is 0 (opt-in, untested with our launch stack); `dft_128atom_test` and `dft_1024_scf` are not stages of the campaign (Max, 881528e), their launchers `submit-qe-kconv-lux.sh` and `submit-qe-1024-lux.sh` remain for hand-run k-point tests and the 1,024-atom SCF (default 16 nodes from the launch-plan row); the declared `blocked:` field on `ood_committee` is ours. See recipes/w-alloy-lux/README.md.

All 30 campaign stages have a group-agent assignment and reviewer. The coordinator (`campaign_agents tick`) walks the DAG, runs plan/execute stages, records state, and holds dependents on failed reviews. This is supervised orchestration, not fully autonomous science: compute remains approval-gated, and external inputs and owner choices below are required. Restart the coordinator with another `tick`; stage scripts provide their own checkpoint/reuse behavior where implemented.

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

## End-to-end blockers

These are real data or approval inputs, not work an agent may safely invent:

| Pipeline segment | Required to proceed | Current status |
| --- | --- | --- |
| 3D reactor geometry and neutron transport | Already generated; no geometry setup is outstanding | `../walloy-run-pka/radiation/demo-sector/geometry/dagmc.h5m` and `geometry.json`; completed 32-seed OpenMC spectrum at `../walloy-run-pka/radiation/demo-sector/neutron-spectrum.json` (32 million histories). This is the generic EU-DEMO HCPB sector model and its physics qualification remains unvalidated. |
| Radiation / PKA | Already staged and run | `../walloy-run-pka/radiation/pka-spectrum-reaction.json`, `pka-spectrum-cascade.json`, `pka-spectrum.json`; SPECTRA-PKA run record is `../walloy-run-pka/logs/spectra-pka-run.json` (`STRUCTURALLY_VALID`, `numerical_validation: NOT_VALIDATED`). Do not rebuild or request the 3D geometry. To use these in another run, set `NEUTRON_SPECTRUM_FILE` / `PKA_SPECTRUM_FILE` to the relevant files or copy the radiation directory into that run's `OUTPUT_DIR`. |
| 1,024-atom DFT and migration | Signed `dft_1024_scf` approval and job resources; relaxed endpoints and separate cost/approval for defect migration | The 5b production SCF and NEB budget remain undecided. |
| Fine-tuning / AL | Finished `FT_ROUNDS`, ensemble jobs and approvals; AL tier, temperature, seeds, and per-cycle compute budget | Active-learning stage currently prepares configs; the engine's live loop is a separate manual run. |
| Material response | Qualified MLIP plus approved cascade, competing-phase, elastic and kinetics jobs; complete cluster-dynamics config | Classifier can run once required cascade and kinetics reports exist. Missing quantities intentionally remain “not assessable.” |
| Transmutation response | Stored multi-step irradiation inventory, spectrum kind, citation, and a supported downstream model | Inventory is not generated in this campaign; current classifier has no transmutation input, so timeline output is reported separately, not scored. |

The coordinator DAG now makes `pka_spectra` precede `cascades`, and makes every downstream MLIP stage wait for `mlip_qualification`. These edges prevent premature scheduling; they do not replace the external inputs or approvals above.

The mandatory starting model is already fine-tuned on round-0 labels (see [STARTING_MODEL_2026-12-08.md](./STARTING_MODEL_2026-12-08.md)); those labels are provenance of the initializer, not a missing campaign task. `mlip_qualification` can evaluate the configured `FT_INIT` directly. New QE/AL rounds are inputs only to later fine-tune/ensemble updates and must not block qualification of the existing starter.

`execution_policy.allow_unqualified_mlip: true` means a failed or missing MLIP qualification is reported but does not block exploratory downstream MLIP stages. Those stages still require their normal resource approvals, model files, and runtime inputs. `_common.sh` writes `OUTPUT_DIR/exploratory-mlip/<stage>.json`, emits an `EXPLORATORY_MLIP=1` warning, and records the qualification reason and model-file hashes. This does not pass the qualification gate: only a passing qualification record is design-basis, and intrinsic execution failures still stop the stage. Unvalidated radiation/PKA provenance likewise remains a warning and is carried into downstream provenance.

## Gated stages and how each is launched

| Stage | Name | Launcher | Cost (runbook) |
| --- | --- | --- | --- |
| 8 | 1,024-atom SCF (hand-run; approval scope `dft_1024_scf`, not a stage) | `deployments-lux/launchers/submit-qe-1024-lux.sh` (prints; `SUBMIT=1` submits; accounts csc709, ven136, lrn130) | 5a probe up to 32 node-hours (16 nodes, 2 h); one 1,024-atom SCF 240-1,800 node-hours (16 nodes, 15-113 h wall, chained jobs by checkpoint exit 75); cost table in APPROVAL_DECISIONS_REQUIRED.md Decision 1 |
| 9 | `defect_migration` | `stages/defect_migration.sh` (prepare only: 16-atom proxy NEB inputs on the login node; the NEB energies are dispatched separately after approval) | preparation is CPU; NEB cost 10^3-10^5 node-hours, very low confidence (runbook) |
| 10 | `active_learning` | `stages/active_learning.sh` (`AL_*` variables per run) | not estimated; one run per (tier, temperature) |
| 11 | `finetune` | `stages/finetune.sh` (`FT_ROUNDS` required; `BUILD=1` builds the set; the training sbatch is printed, never submitted) | 1 node, about 4 h per job |
| 16 | `dft_validation` | `stages/dft_validation.sh` (prepare only; labelling is manual) | small QE validation sets, never training data |
| 14, 17, 18, 20, 21, 22, 25 | MLIP stages: `md_thermal_expansion`, `host_properties`, `alloy_sro_mc`, `alloy_elastic`, `cascades`, `competing_phases`, `defect_neb_mlip` | their scripts in `stages/` | per stage header; approve after qualification |

Stage numbers are positions in `campaign.yaml`. `material_classification` is stage 29 there (CPU, no approval); its script and the `stage_16_material_classification` key in `STAGE_EXECUTION_CONTROL.yaml` use an older numbering.

The coordinator advances stages whose dependencies and approval gates are satisfied. It cannot generate missing DFT labels or relaxed endpoints without their separate compute runs. `active_learning.sh` prepares its production config but does not launch the live engine AL loop; fine-tune scripts print training-job commands for an owner-approved submission.

## Environment

Every stage script needs `MATSIM_AGENTS_REPO` and `MATSIM_PY` (or `MATSIM_CONTAINER=1` with `MATSIM_SIF`). `OUTPUT_DIR` defaults to `walloy-run-<date>` in the current directory. The engine pin is checked unless `ENGINE_PIN_CHECK=skip`.

## RUN_MODE

[config/STAGE_EXECUTION_CONTROL.yaml](../config/STAGE_EXECUTION_CONTROL.yaml) holds `RUN_MODE: plan`. Only `stages/material_classification.sh` reads it (environment, then `stage_16_material_classification.run_mode`, then the top-level `RUN_MODE`). Changing it does not start any other stage.

## Round 0 (finished or running, outside the gated stages)

Round-0 labels are the 54-site cell (2,270 frames) at 180 / 2160 Ry. Use finished round directories as `FT_ROUNDS`; a round still labelling has no `labelled.extxyz` and is refused with exit 3.
