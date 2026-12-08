# w-alloy-lux: engine capability status (2026-12-07)

> Merge note (Max's w-alloy-lux-dft-off-spectra-fix tip 9e165ff, 2026-12-07): this document is Max's text. Where it differs from this branch, this branch wins: launch stack `lux_srun_pw` with `-npool` (OMP 16, `--cpu-bind=cores`); `QE_CHECKPOINT` default is 0 (opt-in, untested with our launch stack); `dft_128atom_test` is kept; `dft_1024_scf` is deferred and `blocked:` in campaign.yaml (not a prerequisite; the 5a probe and 5b budget are optional); the declared `blocked:` fields on finetune, ood_committee, transmutation_timeline, material_classification and dft_1024_scf are ours. See recipes/w-alloy-lux/README.md.

Engine pin: `d48ea6a5` (`engine.commit` in [campaign.yaml](../campaign.yaml)), equal to `ORNL/matsim-agents` `main`. Nothing is dispatched; see [READY_TO_ACTIVATE.md](./READY_TO_ACTIVATE.md) for what is decided and how each gated stage is launched.

"Wired" means the stage script and its config exist and run in plan mode against this pin. It does not mean the stage has run.

## Wired capabilities

| Capability | Where | Notes |
| --- | --- | --- |
| QE checkpoint/restart | `config/qe-checkpoint-lux.yaml`, `deployments-lux/campaigns/qe-1024/qe_1024_job.sbatch` | `QE_CHECKPOINT=1` is opt-in (default 0 in this branch); exit 75 means resumable, and resubmitting the same `CALC_DIR` resumes. |
| SCF solver profile | `engine.scf_profile: hard-metal-conservative` | Engine #163. Studio no longer patches `pw.in`. |
| HydraGNN fine-tune | `stages/finetune.sh` | Branch-7 (OMat24) only. Variants: magnetic 2 (moment-size head) plus control 0, `node_sum` readout. Needs `FT_ROUNDS`; the training sbatch is printed, never submitted. |
| MLIP qualification | `stages/mlip_qualification.sh` | Engine `mlip_qualification_gate.py`, with limits from the engine's `benchmarks/refractory_physics/{pbe,gate}.yaml`. Every MLIP stage requires a passing result (`require_qualified_model`). |
| Active learning | `stages/active_learning.sh`, `config/al.yaml` | Engine #165 production template: size-tiered labels, four-seed ensemble. One run is one (tier, temperature). |
| Radiation inputs and cascades | `radiation_inputs.sh`, `pka_spectra.sh`, `cascade_tde.sh`, `cascades.sh` | Gated on a qualified model. |
| Competing phases and transmutation | `competing_phases.sh`, `transmutation_timeline.sh` | Engine #164; exit 6 on an older pin. |
| Kinetics | `defect_catalog.sh`, `defect_neb_mlip.sh`, `kmc.sh`, `kinetics_sources.sh`, `cluster_dynamics.sh` | Engine #128. Both kinetics configs hold no `null` values; the stages wait for their upstream outputs. |
| Material classification | `stages/material_classification.sh` | Engine #161 and #162; CPU, exits 3 until the cascade report and cluster-dynamics result exist. |

## Not supported on purpose

- Multi-head routing, branch weighting and fused heads are not used. Inference is branch-7 only, enforced in the engine by `inference_head: Literal["OMat24"]` in `backends/mlip/config.py`.

## Not verified by a run

- No QE, fine-tune, qualification or MLIP stage has produced output for this campaign at this pin.
- The 1,024-atom SCF has no measured GPU memory or startup time; the 5a probe exists to measure it.
- Costs and the open decisions are in [APPROVAL_DECISIONS_REQUIRED.md](./APPROVAL_DECISIONS_REQUIRED.md).
