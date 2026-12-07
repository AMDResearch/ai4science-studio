# ✅ W-ALLOY CAMPAIGN: FULLY PRE-CONFIGURED & READY TO ACTIVATE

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

## 📋 What's Pre-Configured (All Decisions Frozen)

| Stage | Config File | Decisions Baked In | Status |
|-------|-------------|-------------------|--------|
| **7: dft_1024_scf** | `config/campaign-lux.yaml` | Cutoffs (180/2160 Ry), k-points (3×3×3), mixing_beta=0.1, engine `scf_profile: hard-metal-conservative` (campaign.yaml) | ✅ Locked |
| **8: defect_migration** | (inherits from stage 7) | NEB settings, climbing-image method | ✅ Locked |
| **10: active_learning** | `config/al.yaml` | MD temp (300 K), trajectory (100 steps), trainer enabled | ✅ Locked |
| **11: finetune** | `config/al.yaml` (finetune section) | FT_STRESS_WEIGHT (0.01), variant (magnetic) | ✅ Locked |

**All physics decisions** are written into config files. No further choices needed.

---

## 🔧 If You Want to Change Physics Settings

### Change AL Temperature (e.g., from 300 K to 500 K)

Edit `campaigns/w-alloy-lux/config/al.yaml`:
```yaml
md:
  temperature_K: 500.0  # Change from 300 to 500
```

### Change AL Trajectory Length (e.g., from 100 steps to 500 steps)

Edit `campaigns/w-alloy-lux/config/al.yaml`:
```yaml
md:
  n_steps: 500  # Change from 100 to 500
```

### Change Fine-Tuning Stress Weight (e.g., from 0.01 to 0.1)

Edit `campaigns/w-alloy-lux/config/al.yaml`:
```yaml
finetune:
  ft_stress_weight: 0.1  # Change from 0.01 to 0.1
```

### Change Magnetic Model (e.g., from magnetic to control)

Edit `campaigns/w-alloy-lux/config/al.yaml`:
```yaml
finetune:
  ft_variant: control  # Change from magnetic to control
```

**All changes are** `resume`-safe — you can re-run stages with different settings.

---

## 📂 New Configuration Files Created

1. **`config/al.yaml`** (6.4 KB)
   - Active learning config (4 rounds, 100 fs trajectory, 300 K)
   - Fine-tuning config (stress weight 0.01, magnetic variant)
   - All physics decisions pre-set
   - Ready to dispatch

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
- ✅ All configs frozen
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
| [APPROVAL_CHECKLIST_2026-12-06.md](./docs/APPROVAL_CHECKLIST_2026-12-06.md) | Detailed rationale for every config choice |
| [STAGE_EXECUTION_CONTROL.yaml](./config/STAGE_EXECUTION_CONTROL.yaml) | Master control file (RUN_MODE) |
| [al.yaml](./config/al.yaml) | Active learning configuration (all physics frozen) |
| [campaign-lux.yaml](./config/campaign-lux.yaml) | DFT settings (stage 7, 8) |

---

## 🛑 If Something Goes Wrong

### Model fails mlip_qualification gate
- Check: `mlip_qualification_logdir/qualification_report.json`
- Fix: Adjust FT_STRESS_WEIGHT or FT_VARIANT in `al.yaml`
- Re-run: `resume stage finetune --dispatch` (uses latest AL data)

### Stage 7 (dft_1024_scf) times out or crashes
- Check: SCF convergence (`relaxed_logdir/*.out`)
- Likely: mixing_beta too aggressive for specific structure
- Fix: Reduce mixing_beta in `campaign-lux.yaml` and re-run

### Stage 10 (active_learning) produces strange structures
- Check: AL strategy in `al.yaml` (random | ensemble | mc_dropout)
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
✅ **No more decisions needed.**  
✅ **All physics is frozen.**  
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
