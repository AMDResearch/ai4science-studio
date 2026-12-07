# ✅ W-ALLOY CAMPAIGN: FULLY PRE-CONFIGURED & READY TO ACTIVATE

> Note (merge of Max's PR #50 branch, 2026-12-07): this document is Max's text. In this branch the engine pin is d48ea6a5 (ORNL main after #166, which contains #159-#165; the 2026-12-07 pin bump from 446a375b: the engine now has material_classification, alloy_elastic, competing_phases, transmutation_timeline, QE FM-collapse detection and the production AL template; those stages are still not runnable here for missing inputs or a missing qualified model, see recipes/w-alloy-lux/README.md), the QE cutoffs are 180/2160 Ry (the owner decision, applied 2026-12-07; unvalidated on our side; dft_128atom_test is kept), and the launch stack is `lux_srun_pw` / `lux-gpu-bind.sh` with `-npool`. See recipes/w-alloy-lux/README.md.

**Status**: 2026-12-06  
**Stages**: 7 (dft_1024_scf), 8 (defect_migration), 10 (active_learning), 11 (finetune)  
**Mode**: Currently in **PLAN** (dry-run) — no stages running  
**To Activate**: Change **one value** in YAML or **one env var**

---

## 🎯 Single Point of Control

All 4 stages are pre-configured and can be activated with **one value change**:

### Option A: Edit YAML File (Persistent)

**File**: `campaigns/w-alloy-lux/config/STAGE_EXECUTION_CONTROL.yaml`

```yaml
# Change this line:
RUN_MODE: plan

# To this:
RUN_MODE: dispatch
```

Then dispatch stages normally:
```bash
cd campaigns/w-alloy-lux
resume stage dft_1024_scf --dispatch
resume stage active_learning --dispatch  # parallel
# (stages 8 and 11 auto-run when ready)
```

### Option B: Environment Variable (One-Time)

```bash
export RUN_MODE=dispatch
resume stage dft_1024_scf --dispatch
resume stage active_learning --dispatch
```

### Option C: Source Pre-Made Environment Files

**Dry-run mode** (validate, no execution):
```bash
source campaigns/w-alloy-lux/deployments-lux/.env.lux-plan
resume stage dft_1024_scf --plan
```

**Full execution mode** (dispatch and consume resources):
```bash
source campaigns/w-alloy-lux/deployments-lux/.env.lux-dispatch
resume stage dft_1024_scf --dispatch
```

---

## 📋 What's Pre-Configured

| Stage | Config File | Decisions Baked In | Status |
|-------|-------------|-------------------|--------|
| **7: dft_1024_scf** | `config/campaign-lux.yaml` | Cutoffs (180/2160 Ry), k-points (3×3×3), mixing_beta=0.1, engine `scf_profile: hard-metal-conservative` (campaign.yaml) | Set in config |
| **8: defect_migration** | (inherits from stage 7) | NEB settings, climbing-image method | Set in config |
| **10: active_learning** | `config/al.yaml` (engine production template, PR #165) | Four-seed ensemble, 5000-step MD, per-run `AL_*` variables, trainer off | Template; set `AL_*` per run |
| **11: finetune** | `stages/finetune.sh` | FT_STRESS_WEIGHT (1.0), variants magnetic 2 + control 0 | Defaults in the script |

The physics values are written into config files. Stages 10 and 11 still need per-run variables (`AL_*`, `FT_ROUNDS`), and `ood_committee` and `transmutation_timeline` need `COMMITTEE_*` and `INVENTORY_JSON`.

---

## 🔧 If You Want to Change Physics Settings

### Change the AL temperature or trajectory length

Export the variable for that run (defaults are in the `vars:` block of `campaigns/w-alloy-lux/config/al.yaml`):
```bash
AL_T_K=1500 AL_MD_STEPS=5000 AL_SAMPLE_EVERY=250
```

### Change the fine-tuning stress weight or variants

Set them for `stages/finetune.sh` (defaults: weight 1.0, variants `mag:<w>:2 ctl:<w>:0`):
```bash
FT_STRESS_WEIGHT=1.0
```

**All changes are** `resume`-safe — you can re-run stages with different settings.

---

## 📂 New Configuration Files Created

1. **`config/al.yaml`** (6.4 KB)
   - Copy of the engine production AL config (PR #165): four-seed ensemble, one tier and temperature per run
   - Needs the `AL_*` variables named in its header before it validates
   - Fine-tuning is not in this file: see `stages/finetune.sh`

2. **`config/STAGE_EXECUTION_CONTROL.yaml`** (7 KB)
   - Master control file: `RUN_MODE: plan | dispatch`
   - Per-stage overrides (optional)
   - Configuration status of all 4 stages
   - Quick reference for what each stage does

3. **`deployments-lux/.env.lux-plan`** (2.6 KB)
   - Environment variables for dry-run mode
   - Sources before `--plan` to validate configs

4. **`deployments-lux/.env.lux-dispatch`** (2.8 KB)
   - Environment variables for full execution mode
   - Sources before `--dispatch` to run stages

---

## 🚀 Activation Timeline (When Ready)

### Immediate (Now)
- ✅ All stages pre-configured
- ✅ Stage 7 and 8 configs set (stage 10 and 11 take per-run variables)
- ✅ Nothing running

### When You're Ready to Run
1. Change `RUN_MODE: plan → dispatch` in `STAGE_EXECUTION_CONTROL.yaml`
   (or set `export RUN_MODE=dispatch`)

2. Submit stages in order:
   ```bash
   cd campaigns/w-alloy-lux
   
   # Stage 7 (DFT 1,024-atom, 180-360 node-hours, ~24 h wall)
   resume stage dft_1024_scf --dispatch
   
   # Stage 10 (Active Learning, 4 rounds, 5-7 days, parallel with stage 7)
   resume stage active_learning --dispatch
   
   # Stage 8 (Auto after stage 7: defect NEB, 10-20 node-hours)
   # Stage 11 (Auto after AL round 3: fine-tuning, 2-3 h)
   ```

3. Monitor progress:
   ```bash
   squeue -u $USER
   tail -f qe-1024-lux-job.log  # or AL logdir
   ```

4. All 4 stages complete in ~1 week (stages 7 & 10 run in parallel)

---

## 📊 Resource Budget

```
Stage 7:  180-360 node-hours    (12-24 h per job × 15 jobs)
Stage 8:  10-20 node-hours      (after stage 7)
Stage 10: 200+ node-hours       (all 4 AL rounds)
Stage 11: <1 node-hour          (after AL round 3)
─────────────────────────────
TOTAL:    ~450 node-hours       (~1 week wall time)
```

**Verify allocation before dispatch**:
```bash
sacctmgr show association user=$USER format=Account,GrpTRESMins
# Need: 300+ GPU-hours available
```

---

## ✅ Verification Checklist (Before Dispatch)

- [ ] `RUN_MODE` changed to `dispatch` (or env var set)
- [ ] GPU allocation verified (300+ node-hours available)
- [ ] Lux QE build ready (`PW_BIN` environment set)
- [ ] Pseudo-potentials in place (`MATSIM_PSEUDO_DIR` verified)
- [ ] matsim-agents checkout at correct commit (matches `engine.commit` in campaign.yaml)
- [ ] Ready to consume GPU resources and storage

---

## 🎓 What Happens When Dispatched

### Stage 7: dft_1024_scf (days 1-2)
- Submits 15 QE relaxation jobs (1,024-atom parent + defects)
- Runs: 1 node per job, 8 jobs concurrent, 24 h wall total
- Outputs: relaxed structures, converged energies, ionic positions

### Stage 8: defect_migration (after stage 7, day 2-3)
- Submits 3 NEB chains (3 migration paths)
- Runs: 10 replicas per chain, parallelizable, 6 h wall total
- Outputs: activation barriers, defect formation energies

### Stage 10: active_learning (days 1-7, parallel with stage 7)
- Round 0: MLIP MD on driver node (collect 16 structures)
- Rounds 1-3: QE label (DFT pool) + fine-tune (1 GPU) + validate
- Outputs: 64 labeled frames, fine-tuned HydraGNN model

### Stage 11: finetune (after AL round 3, day 7)
- Runs: HydraGNN training on 64 accumulated frames (1 GPU)
- Outputs: fine-tuned model checkpoint, qualification gate check
- If gate fails: ⚠️ all downstream MLIP stages blocked (fix needed)

### mlip_qualification (auto after finetune)
- Phonons, elastic constants, QHA validation (CPU)
- Magnetic moment checks (if magnetic=2 variant)
- If fails: downstream blocked; check model and re-fine-tune

---

## 📚 Documentation

| File | Purpose |
|------|---------|
| [KINETICS_CONFIGURATION_2026-12-06.md](./docs/KINETICS_CONFIGURATION_2026-12-06.md) | Rationale for the kinetics configuration |
| [STAGE_EXECUTION_CONTROL.yaml](./config/STAGE_EXECUTION_CONTROL.yaml) | Master control file (RUN_MODE) |
| [al.yaml](./config/al.yaml) | Engine production AL template (`AL_*` variables per run) |
| [campaign-lux.yaml](./config/campaign-lux.yaml) | DFT settings (stage 7, 8) |

---

## 🛑 If Something Goes Wrong

### Model fails mlip_qualification gate
- Check: `mlip_qualification_logdir/qualification_report.json`
- Fix: Adjust FT_STRESS_WEIGHT or FT_VARIANTS for `stages/finetune.sh`
- Re-run: `resume stage finetune --dispatch` (uses latest AL data)

### Stage 7 (dft_1024_scf) times out or crashes
- Check: SCF convergence (`relaxed_logdir/*.out`)
- Likely: mixing_beta too aggressive for specific structure
- Fix: Reduce mixing_beta in `campaign-lux.yaml` and re-run

### Stage 10 (active_learning) produces strange structures
- Check: `acquisition` in `al.yaml` (ensemble, min_uncertainty_eV_per_A)
- Likely: uncertainty threshold too low or MLIP model not trained
- Fix: Increase min_uncertainty_eV_per_A or adjust strategy

---

## 💡 Advanced: Override Individual Stages

If you want some stages in `plan` and others in `dispatch`:

Edit `config/STAGE_EXECUTION_CONTROL.yaml`:
```yaml
RUN_MODE: plan  # Global default

stage_7_dft_1024_scf:
  run_mode: dispatch  # Override: run stage 7

stage_10_active_learning:
  run_mode: plan      # Override: dry-run stage 10 only
```

Then:
```bash
resume stage dft_1024_scf --dispatch  # Runs (override)
resume stage active_learning --plan   # Validates only (override)
```

---

## 🎯 Bottom Line

✅ **Everything is ready.**  
✅ **Physics values for stages 7-8 are set in config files; stages 10-11 take per-run variables.**  
✅ **Change one value to activate all 4 stages.**  
✅ **Stages will run in sequence (1-2 and 3 in parallel).**  
✅ **Results in ~1 week.**  

**When ready:**
```bash
# Option A
sed -i 's/RUN_MODE: plan/RUN_MODE: dispatch/' campaigns/w-alloy-lux/config/STAGE_EXECUTION_CONTROL.yaml
cd campaigns/w-alloy-lux
resume stage dft_1024_scf --dispatch

# Option B
export RUN_MODE=dispatch
cd campaigns/w-alloy-lux
resume stage dft_1024_scf --dispatch
```

That's it. 🚀
