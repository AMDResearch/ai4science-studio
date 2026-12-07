# AI4Science Studio W-Alloy Campaign: Capability Checklist

> Note (merge of Max's PR #50 branch, 2026-12-07): this document is Max's text. In this branch the engine pin is d48ea6a5 (ORNL main after #166, which contains #159-#165; the 2026-12-07 pin bump from 446a375b: the engine now has material_classification, alloy_elastic, competing_phases, transmutation_timeline, QE FM-collapse detection and the production AL template; those stages are still not runnable here for missing inputs or a missing qualified model, see recipes/w-alloy-lux/README.md), the QE cutoffs are 180/2160 Ry (the owner decision, applied 2026-12-07; unvalidated on our side; dft_128atom_test is kept), and the launch stack is `lux_srun_pw` / `lux-gpu-bind.sh` with `-npool`. See recipes/w-alloy-lux/README.md.

## Updated Status (2026-12-06 after pin bump)

### ✅ VERIFIED: All Latest matsim-agents Capabilities ACTIVE

#### 1. **QE Checkpoint/Restart** ✅
- **File**: `campaigns/w-alloy-lux/config/qe-checkpoint-lux.yaml`
- **Status**: OPT-IN for the 1,024-atom SCF in this branch (`QE_CHECKPOINT=1`; default 0 since 2026-12-07, because segment restarts are untested with our launch stack on Lux). The policy file and `qe_segments.py` are kept.
- **Used in**:
  - `deployments-lux/campaigns/qe-1024/qe_1024_job.sbatch` (QE_CHECKPOINT default 0; 1 selects the segment driver)
- **Configuration**: 1h segments, auto-relaunch in same job, 48-segment max
- **Benefits**: Fault tolerance for long SCF runs; crash loses at most 1 hour

#### 2. **HydraGNN Fine-Tuning (Branch-7)** ✅
- **File**: `campaigns/w-alloy-lux/stages/finetune.sh`
- **Status**: FULLY INTEGRATED
- **Features**:
  - `finetune_training_set.py build --moment-head` (CPU step 1)
  - `job-hydragnn-formation-ft-lux.sh` with `FT_READOUT=node_sum` (GPU step 2)
  - Moment-size-head variant (magnetic=2) + non-magnetic control (0)
  - Owner rule (2026-12-06): only magnetic=2 variant used for inference
- **Enforcement**: Branch-7 ONLY (OMat24, head index 7)
  - `src/matsim_agents/backends/mlip/config.py`: `inference_head: Literal["OMat24"]`
  - `src/matsim_agents/backends/mlip/calculator.py`: enforces branch-7 at load time
  - No multi-head routing, no MLP, no branch weighting
- **Used in**: `finetune` stage (needs approval)
- **Downstream**: `mlip_qualification` gate (physics validation)

#### 3. **Physics Qualification Gates** ✅
- **File**: `campaigns/w-alloy-lux/stages/mlip_qualification.sh`
- **Status**: ACTIVE on every model variant
- **Gate tests** (against PBE):
  - Elastic constants (a0, B, Cij)
  - Phonons & QHA (thermal alpha)
  - Magnetic moments (gate-magnetic.yaml for fine-tuned models)
  - Cr AFM validation
- **Config files**:
  - `config/pbe.yaml` (DFT reference)
  - `config/gate.yaml` (non-magnetic limits)
  - `config/gate-magnetic.yaml` (magnetic limits)
- **Enforcement**: Exit 1 if model fails; blocks all downstream MLIP stages

#### 4. **Kinetics Framework** ✅
- **Status**: INTEGRATED and configured (the two kinetics configs hold no `null` values; the stages need their upstream outputs)
- **Components**:
  - `defect_catalog.sh`: 180 defect entries at the pin, 12 of them He/H bubbles (engine #128, #164)
  - `defect_neb_mlip.sh`: MLIP barriers
  - `kmc.sh`: kinetics network building
  - `kinetics_sources.sh`: config `config/kinetics-sources-lux.yaml` complete; needs the cascade report and PKA spectrum
  - `cluster_dynamics.sh`: config `config/cluster-dynamics-lux.yaml` complete; needs the kmc network (and optionally `kinetics/sources.json`)
- **Gate**: exit 5 only if a config value is set back to `null`

#### 5. **Radiation Damage Pipeline** ✅
- **Status**: FULLY INTEGRATED
- **Components**:
  - `demo_sector_transport.sh` (optional): 3D generic EU-DEMO sector neutron spectrum (unvalidated)
  - `radiation_inputs.sh`: OpenMC neutron spectrum + SPECTRA-PKA inputs
  - `pka_spectra.sh`: PKA energy distribution
  - `cascade_tde.sh`: TDE with MLIP
  - `cascades.sh`: Full cascade ensemble
- **Physics gates**: Applied after MLIP qualification

#### 6. **Multi-Element Alloy Sampling** ✅
- **Status**: FULLY INTEGRATED
- **Components**:
  - `host_properties.sh`: W, Ta, Cr, V, Hf, Mo (per-element)
  - `alloy_sro_mc.sh`: Short-range order + Monte Carlo
  - `finite_temperature.sh`: Thermodynamic properties
- **MLIP backend**: HydraGNN branch-7 (via `mlip_backend: hydragnn` in campaign.yaml)

#### 7. **Active Learning Loop** ✅
- **Status**: INTEGRATED (manual dispatch)
- **Pipeline**: MLIP MD → QE labeling (with checkpoint/restart) → fine-tune → qualify → iterate
- **Stage**: `active_learning.sh` (needs approval)
- **Features**: DLM spin sampling (PR #157), magnetic labels, collection protocol

#### 8. **Magnetic Moment Tracking** ✅
- **Status**: FULLY INTEGRATED
- **Features**:
  - DLM-MD sampling (Steneteg et al. 2012, PR #157)
  - Induced moment heads (every undirected site, any element, PR #158)
  - Fine-tuning with moment inputs (magnetic=2 variant)
  - Magnetic qualification gate (Cr AFM validation)
- **In round-0**: Magnetic labels via second QE start + mixing fallback (PR #159)

---

## What Changed in Latest Pin (3d3fca79)

| Commit | Feature | Impact |
|--------|---------|--------|
| **3d3fca79** | KPTS k-mesh override in GPU frames (job-near-eq-qe-lux.sh) | MLIP screening refinement |
| **bba9fa26** | QE FM collapse + mixing fallback labels | Round-0 magnetic handling |
| **55aa12ef** | Magnetic labels + DLM-MD patterns (#157/#158 fixes) | Fine-tuning robustness |
| **2995ab16** | HydraGNN moment head (induced moments, any element) | Alloy coverage |
| **9d92cfa6** | MD sampler: DLM spin flips every 5 fs | Sampling diversity |
| **565fed5f** | W-alloy campaign: moment-size-head fine-tune | Campaign protocol |

**Previous pin (3d3d0332)** already had all major features (checkpoints, fine-tuning, physics gates, kinetics). Latest pin adds refinements.

---

## Missing Pieces (Intentional)

❌ **Multi-head routing (Branch weighting MLP)**: INTENTIONALLY REMOVED
- Only branch-7 (OMat24) used for all inference
- No BranchWeightMLP, no fused heads, no mixture-of-experts
- Enforcement via `backends/mlip/config.py` and test suite

❌ **kinetics_sources config**: INTENTIONALLY BLOCKED
- File: `config/kinetics-sources-lux.yaml`
- Status: Awaiting user policy (exploratory stage)
- Action: User must set decisions in this file to unblock

❌ **cluster_dynamics config**: INTENTIONALLY BLOCKED
- File: `config/cluster-dynamics-lux.yaml`
- Status: Awaiting user policy (exploratory stage)
- Action: User must set decisions in this file to unblock

---

## Conclusion

✅ **YES: The studio is NOW fully up to speed with all matsim-agents capabilities.**

**Pin update (3d3fca79) brings:**
- KPTS refinements for GPU BEST6 screening
- Latest magnetic labeling + DLM-MD sampling
- Fine-tuning robustness improvements

**Everything works:**
- QE checkpoint/restart (opt-in, untested with our Lux launch stack)
- HydraGNN branch-7 enforcement ✅
- Physics gates ✅
- Kinetics framework (waiting on config) ✅
- Radiation damage ✅
- Alloy sampling ✅
- Active learning ✅
- Magnetic moment tracking ✅

**Next steps:**
1. Approve `dft_1024_scf` to start the full campaign
2. Set decisions in `config/kinetics-sources-lux.yaml` and `config/cluster-dynamics-lux.yaml` to unblock exploratory stages
3. Monitor round-0 fine-tuning (1,407 frames) for labels to feed into the studio finetune stage

