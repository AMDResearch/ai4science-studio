# Approval decisions required (w-alloy-lux)

Updated 2026-12-08. Pin: engine `1aae4b4c`. Only the dft_1024_scf 5a probe has been dispatched (jobs 467354 and 467391, decision 1); no timing came out of it. Stage scripts prepare and validate; compute is launched by hand after the decision below. Per-stage prerequisites and commands: [APPROVAL_CHECKLIST_2026-12-06.md](APPROVAL_CHECKLIST_2026-12-06.md).

## Already decided (no action, listed so nobody re-asks)

| Item | Value | Where it is set |
|------|-------|-----------------|
| QE cutoffs, k-mesh | 180/2160 Ry; 3x3x3 on the 1,024-site cell, 6x6x6 on 54 sites | the engine file at the pin (`examples/fusion_bcc_1024/campaign.yaml`; owner, 2026-12-05) |
| Smearing, `conv_thr` | `mv` 0.010 Ry; 1e-9 Ry | `qe.conv_thr_ry` overlay in `prepare-walloy-lux.sh` (`AI4S_QE_CONV_THR_RY`, default 1.0e-9; owner, 2026-12-06); `mv` 0.010 Ry is the engine file's |
| SCF solver | engine profile `hard-metal-conservative` (mixing_beta 0.1, mixing_ndim 12); Studio does not patch `pw.in` | `campaign.yaml` `engine.scf_profile` |
| MLIP | HydraGNN branch-7 (OMat24) only, spin 1.0 | `campaign.yaml` |
| Fine-tune | stress weight 1.0; variants `mag` (moment head, `magnetic=2`) and `ctl` (`magnetic=0`) | `stages/finetune.sh` defaults (owner, 2026-12-06) |
| Fine-tune start | fine-tune 1 `mh` (magnetic 2, lr 3e-5, weights 1/1), control from its `ctrl` twin; not qualified (initializer only) | `campaign.yaml` inputs `FT_INIT`, `FT_CONTROL_INIT` (owner, 2026-12-08; `docs/STARTING_MODEL_2026-12-08.md`) |
| Active learning | engine production config: size-tiered labels, 10-member ensemble, mixing_beta 0.1 + mixing_ndim 12 (owner, 2026-12-08) | `config/al.yaml` (engine `campaigns/wtacrvhfmo/al.yaml` with those two changes) |
| QE checkpoint/restart | 3,600 s segments | `config/qe-checkpoint-lux.yaml` |

The earlier 100-step, 300 K MD choice and the `FT_STRESS_WEIGHT=0.01` default are withdrawn: they described a different AL design.

## Decision 1: Lux budget for the 1,024-atom SCF (stages `dft_1024_scf`, `defect_migration`)

Source: runbook cost table (`material_science/models/matsim-agents/recipes/w-alloy-lux/runbook.md`).

| Step | Cost |
|------|------|
| 5a timing probe (3 SCF steps, 16 nodes, 2 h cap) | up to 32 node-hours |
| 5b one full SCF at 180/2160 Ry (16 nodes, npool 4) | 240 to 1,800 node-hours (15 to 113 h wall; the 8-node estimate scaled by the measured 1.6x speedup from 8 to 16 nodes) |
| 5c all 15 inputs (5 structures x NM/FM/AFM) | 15 x the 5b cost |
| Defect NEB, 3 paths | 10^3 to 10^5 node-hours, very low confidence; not plannable before 5a/5b |

The partition is `batch` with a 1-day limit, so one SCF needs chained jobs (checkpoint/restart exit 75, each resubmission needs approval). Every 1,024-atom run, pristine or defected, uses 16 nodes / 128 GPU ranks (owner, 2026-12-08); a 1,024-atom W-alloy test at 40 Ry ran about 400 s per SCF iteration on 16 nodes against 640 s on 8 and 1,140 s on 4. No GPU memory or `wfcinit` measurement of the 180/2160 Ry campaign input exists.

Choose:
- [x] Approve the 5a probe only (up to 16 node-hours); decide 5b from its measured per-iteration time and memory. Recommended. Approved 2026-12-07, account `lrn130`, no QoS. Job 467354 failed at start (no `pw.x` in the pin worktree); job 467391 (8 nodes, 2 h, `npool` 2) timed out without reaching SCF iteration 1 and gave no timing. Job 467391 used about 16 node-hours, the whole 5a allowance, so another probe needs a new approval.
- [x] Approve a second 5a probe on 16 nodes (up to 32 node-hours). Approved 2026-12-08 by the owner, account `lrn130`, reservation `ces-dec8`. Job 470277: the pristine nonmagnetic input with `electron_maxstep` 3 and nothing else changed, 16 nodes, 2 h, `npool` 4, engine build `2a3c7844`, submitted 2026-12-08 17:06.
- [ ] Approve 5b for the pristine nonmagnetic cell: ______ node-hours.
- [ ] Hold DFT stages.

Also record: account (`csc709` is the launcher default; `ven136`, `lrn130` are accepted), QoS name, node and walltime limits (read from `sacctmgr`; only `normal` has been seen).

NEB (`defect_migration`) is not approved by Decision 1: its endpoints are relaxed 1,024-atom cells and its cost is open.

Budget (owner, 2026-12-09): every 1,024-atom run counts against the campaign envelope total of 20,000 node-hours. Each
run still needs its own approval (`agents/approvals/dft_1024_scf.yaml`); a reservation that would take the envelope
past its total is refused.

## Decision 2: First production active-learning cycle (stage `active_learning`)

`config/al.yaml` is one iteration at one cell-size tier and one temperature. Engine defaults: tier 54 sites, 1,000 K, 5,000 MD steps, sample every 250 fs, 12 frames selected, 24 DFT labels, k-points 6x6x6. Tiers are 54, 128, 250, 432 sites (k 6, 5, 4, 3); temperatures 300, 1,000, 1,500, 2,000 K.

Prerequisites, none yet met: 10 fine-tuned ensemble members (`AL_MODEL_0..9`, stage finetune_ensemble) and a labelled round-0 dataset.

Choose for the first cycle:
- [ ] Tier(s): ______ (default 54)
- [ ] Temperature(s): ______ K (default 1,000)
- [ ] Labels per run: ______ (default 200 DFT labels: at least 100 frames per cycle, owner 2026-12-08)
- [ ] Budget for the cycle: ______ node-hours

## Decision 3: MLIP stages that follow qualification

These are gated by `needs_approval` and by `require_qualified_model`: `md_thermal_expansion`, `host_properties`, `alloy_sro_mc`, `alloy_elastic`, `cascades`, `competing_phases`, `defect_neb_mlip`. Their cost is GPU hours on the driver node, not DFT.

- [ ] Approve after `mlip_qualification` passes, per stage (list which): ______
- [ ] `cascades` and `defect_neb_mlip` are gated like the other MLIP stages (no passing qualification record for the model: exit 8). `cascades` also stays exploratory (branch-7 shows NVE energy drift); confirm it may run on that basis.

## Summary

| # | Decision | Choice |
|---|----------|--------|
| 1 | 5a probe / 5b SCF budget, account, QoS | |
| 2 | First AL cycle: tier, temperature, labels, budget | |
| 3 | Which MLIP stages to approve after qualification | |
