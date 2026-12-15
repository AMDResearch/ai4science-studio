# Approval checklist per stage (w-alloy-lux)

Updated 2026-12-08. Pin: engine `1aae4b4c`. Decisions to make: [APPROVAL_DECISIONS_REQUIRED.md](APPROVAL_DECISIONS_REQUIRED.md).

Stage scripts only prepare and validate. Launchers print their command and submit nothing unless `SUBMIT=1`. `RUN_MODE` is read only by `stages/material_classification.sh`; it does not dispatch the other stages.

## Order and dependencies

```mermaid
flowchart LR
    R0[round-0 labels] --> FT[finetune]
    FT --> Q[mlip_qualification]
    Q --> M[MLIP stages]
    FT --> AL[active_learning]
    G[generate_inputs] --> S[dft_1024_scf]
    S --> N[defect_migration]
```

## Step 8: 1,024-atom SCF (hand-run `dft_1024_scf` approval scope; no longer a campaign stage)

- Prerequisites: `generate_inputs` done (15 SCF inputs plus 3 NEB, nothing blocked); pseudopotentials verified (pslibrary 1.0.0 PBE PAW); `PW_BIN` set to the Lux GPU `pw.x`; `resources.dft.enabled: true`.
- Settings (frozen: the engine file `examples/fusion_bcc_1024/campaign.yaml` at the pin plus the overlay in `prepare-walloy-lux.sh`): 180/2160 Ry, k 3x3x3, `mv` 0.010 Ry, `conv_thr` 1e-9; solver profile `hard-metal-conservative`.
- Cost: see Decision 1. Start with the 5a probe.
- Run (prints only without `SUBMIT=1`):
  ```bash
  ACCOUNT=csc709 CALC_DIR=<run>/pristine_nonmagnetic NODES=16 WALLTIME=02:00:00 \
    campaigns/w-alloy-lux/deployments-lux/launchers/submit-qe-1024-lux.sh
  ```
- Restart: segments of 3,600 s relaunch inside the job; a job that ends with exit 75 needs a new submission, which needs approval.
- Open: no GPU memory or startup-time measurement of the campaign input (180/2160 Ry) at 1,024 atoms. Nodes: 16 (128 GPU ranks), owner 2026-12-08.

## Stage 9 `defect_migration`

- Needs relaxed endpoints from stage 8. The script prepares and validates; the QE dispatch is manual.
- Each NEB image is a 1,023 to 1,025 atom SCF: 10^3 to 10^5 node-hours, very low confidence. Needs its own approval after 5a/5b exist.

## Stage 10 `active_learning`

- `stages/active_learning.sh` generates the campaign directory, validates it, and copies the engine production template. It does not start the loop.
- Needs `AL_MODEL_0..9` (stage finetune_ensemble writes them to `ensemble.env`), `AL_SEED_FILES`, `AL_CHECKPOINT`, `AL_BENCH_DIR`, `AL_REFERENCE_MANIFEST`, `HYDRAGNN_DIR`, `PW_BIN`, `PW_WRAPPER`, `PSEUDO_DIR`, and a fresh `AL_OUT` per run (full list in the header of `config/al.yaml`).
- Fails with a clear message when the pinned HydraGNN checkout is missing.
- Decision 2 sets tier, temperature and labels.

## Stage 11 `finetune`

- Needs `FT_ROUNDS`: finished round directories each holding `labelled.extxyz` and `manifest.json` (from `near_equilibrium_qe.py collect`). Exits 3 while a round is incomplete.
- Defaults: stress weight 1.0, variants `mag:1.0:2` and `ctl:1.0:0`, readout `node_sum`. Initial model: fine-tune 1 `mh`
  (`FT_INIT`, control `FT_CONTROL_INIT`; owner 2026-12-08, `docs/STARTING_MODEL_2026-12-08.md`), sha256-checked.
- Plan by default; `BUILD=1` builds the training set on CPU; the 1-node, 4 h training job is submitted by hand.
- Blocked until round-0 labelling finishes.

## Stage 12 `mlip_qualification` (not gated, but every MLIP stage depends on it)

- Writes `model-qualification.json` tied to the SHA-256 of the model files. Stages that run or dispatch check it with `require_qualified_model`; there is no skip.
- Needs the fine-tuned model from stage 11.

## Stages 14, 17, 18, 20, 21, 22, 25 (MLIP, gated)

`md_thermal_expansion`, `host_properties`, `alloy_sro_mc`, `alloy_elastic`, `cascades`, `competing_phases`, `defect_neb_mlip`.

- Default is plan or preview; `RUN=1` (or `DISPATCH=1` for NEB) needs the qualified model.
- `cascades` and `defect_neb_mlip` are exploratory.
- `competing_phases` and the He/H bubbles in `defect_catalog` need engine #164, which is in the pin.

## Stage 16 `dft_validation`

- Prepare only; labelling is manual and the data is validation, never training data. Needs `resources.dft.enabled`.

## Stage 29 `material_classification`

- CPU only, no approval. Mechanisms with no computed evidence are reported "not assessable".
- Runs in plan mode unless `RUN_MODE=dispatch` is in the environment or `stage_16_material_classification.run_mode` is set in `config/STAGE_EXECUTION_CONTROL.yaml`.

## Approval record

| Stage | Approved by | Date | Budget or scope |
|-------|-------------|------|-----------------|
| 8 `dft_1024_scf` 5a probe | | | |
| 8 `dft_1024_scf` 5b | | | |
| 10 `active_learning` first cycle | | | |
| 11 `finetune` | | | |
| MLIP stages (list) | | | |
