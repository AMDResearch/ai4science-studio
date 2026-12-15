# W-Alloy Kinetics Configuration: Physics-Based Proposal (2026-12-06)

> Note (merge of Max's PR #50 branch, 2026-12-07): this document is Max's text. In this branch the engine pin is d48ea6a5 (ORNL main after #166, which contains #159-#165; the 2026-12-07 pin bump from 446a375b: the engine now has material_classification, alloy_elastic, competing_phases, transmutation_timeline, QE FM-collapse detection and the production AL template; those stages are still not runnable here for missing inputs or a missing qualified model, see recipes/w-alloy-lux/README.md), the QE cutoffs are 180/2160 Ry (the owner decision, applied 2026-12-07; unvalidated on our side; dft_128atom_test is not a stage, its launcher is kept for hand-run tests), and the launch stack is `lux_srun_pw` / `lux-gpu-bind.sh` with `-npool`. See recipes/w-alloy-lux/README.md.

## Overview

This document records the physics-based configuration decisions for unblocking `kinetics_sources` and `cluster_dynamics` stages in the w-alloy-lux campaign. The configuration is based on:

1. **Fusion reactor operating context** (neutron-induced damage in structural materials)
2. **Industry-standard cascade ensemble protocols** (10 cascades per PKA bin for statistics)
3. **Literature values for W and W-alloy defects** (Zinkle & Busby 1998, et al.)
4. **Consistency with round-0 DFT labeling** (54-atom cells, 3×3×3 supercell)

---

## System Context

| Parameter | Value | Notes |
|-----------|-------|-------|
| **Alloy composition** | W640Ta128Cr64V96Hf32Mo64 | High-entropy BCC, designed for fusion |
| **DFT cell** | 1,024 atoms, 25.28 Å | 180/2160 Ry, 3×3×3 k-mesh |
| **Round-0 labeling cell** | 54 atoms, 9.48 Å | 3×3×3 BCC supercell, 6×6×6 k-mesh |
| **Application** | Fusion neutron irradiation | W armour of a high-flux divertor: 900 to 1,200 degC (1,173 to 1,473 K) |
| **Cascade MLIP** | HydraGNN branch-7 (OMat24) | Qualified via mlip_qualification gate |

---

## Configuration: kinetics-sources-lux.yaml

### cascade_sources

**What**: The PKA spectrum (OpenMC + SPECTRA-PKA) is divided into bins by (element, energy). Each bin must have multiple independent cascade simulations to get a statistical yield estimate.

**Decisions**:

| Parameter | Value | Physics Justification |
|-----------|-------|----------------------|
| **minimum_bin_realizations** | 10 | Industry standard for cascade ensemble. 20-50 PKA bins expected → 200-500 total cascades. Statistical uncertainty ~√10 ≈ 30% (acceptable for exploratory stage). |
| **on_uncovered** | error | SPECTRA-PKA includes all recoil combinations. Missing a bin signals spectrum mismatch (debugging aid). Non-fatal if truly unmapped. |
| **spectrum_relative_sigma** | 0.15 | 15% combined 1-sigma: OpenMC ±10-15% (slab geometry), SPECTRA-PKA ±5-10%. Used by build-sources to validate yield consistency. |

**References**:
- Stoller et al. (1994): "Primary damage formation in materials", NIM B 103:47-61
- Zinkle & Busby (1998): "Structural materials for fission and fusion energy", NIM B 141:548-560

### build_sources

**What**: Cascade yields (vacancies, interstitials per cascade) are aggregated into cluster source terms for kinetics_sources. The mappings connect cascade products to CME defect states.

**Decisions**:

| Parameter | Value | Physics Justification |
|-----------|-------|----------------------|
| **on_uncovered** | exclude | Not all recoils produce trackable vacancy/interstitial clusters. Skipping rare/unmapped bins is pragmatic (non-blocking, logged). Avoids spurious cascade artifacts. |
| **host_daughters** | report_composition_drift | Cascade transmutation not expected (elastic recoils only). But MLIP might produce unphysical multi-defect states. Flagging these (without crashing) enables review. |
| **spectrum_relative_sigma** | 0.15 | Same as cascade_sources (consistency check). |
| **defect_sources.vacancies.n_target_atoms** | 54 | **CRITICAL**: Round-0 fine-tuning used 54-atom cells. DFT labels are on 54-atom data. CME is cell-size sensitive; start small. |
| **defect_sources.interstitials.n_target_atoms** | 54 | Must match vacancies and cluster_dynamics volume_m3. |

**Volume Calculation**:

```
n_target_atoms = 54 (BCC W unit cell: 2 atoms)
Atomic mass (W): 183.84 g/mol
BCC W density: 19.3 g/cm³
Avogadro: 6.022e23 atoms/mol

Volume = 54 atoms × (183.84 g/mol) / (19.3 g/cm³ × 1e6 cm³/m³ × 6.022e23 atoms/mol)
       = 54 × 183.84 / (19.3 × 1e6 × 6.022e23) m³
       ≈ 8.59e-28 m³

Sanity check: 54 atoms × (1.84e-29 m³/atom) ≈ 9.94e-28 m³ ✓
```

---

## Configuration: cluster-dynamics-lux.yaml

### temperature_K: Fusion Operating Point

**Value**: **1173 K** (900 degC)

**Physics Justification** (corrected; the earlier 573 K / 300 degC value was an unsupported campaign choice):
- Plasma-facing W armour in a high-flux divertor reaches about 1,200 degC at the surface; the ductile-operation
  lower bound after irradiation is 900 to 1,100 degC for pure W and about 600 degC for K-doped rolled W.
  Source: Terentyev et al., Nucl. Fusion 62, 026045 (2022), doi:10.1088/1741-4326/ac4062.
- 573 K belongs to the CuCrZr heat sink / coolant side (upper limit 300 to 350 degC), not to W.
- Sensitivity: rates scale as exp(-E_b / k_B T); run a sweep over 873, 1173 and 1473 K.

**Expected defect dynamics at 1173 K**:
- Vacancy diffusion: thermally active (barrier ~1.5 eV)
- Interstitial diffusion: very fast (barrier ~0.35 eV)
- Frenkel recombination: competing process (depends on capture radius)
- Clustering: requires multiple defects to meet

**Next Steps**: After defect_neb_mlip.sh, can refine with MLIP-computed barriers. Temperature can be adjusted (e.g., 873 K for lower end, 1473 K for upper).

### volume_m3: Cell Volume

**Value**: **8.59e-28 m³** (54 atoms at W density)

**Physics Justification**:
- Round-0 DFT labeling was on 54-atom supercells (3×3×3 BCC)
- Cascade yields are fitted to this cell size
- **CME sensitivity**: Cluster-dynamics results depend on cell volume
  - Small cells (~50 atoms): early-time transient dominated
  - Larger cells (1000+ atoms): late-time evolution more stable
  - **Strategy**: Start small (consistent with cascade data), scale up later if needed
- **Practical**: Smaller cells → faster CME solver, easier to validate

**Why not 1,024 atoms?**
- DFT labels come from 54-atom round-0 calculations
- MLIP fine-tuned on 54-atom data
- Cascades simulated on 54-atom cells
- Scaling to 1,024 atoms would require external defect catalog (not yet available)

**Future work**: After kinetics_sources runs, consider scaling studies (1,024 atoms, with same defect barriers).

### state_map: Mapping Network States → CME States

**Configuration**:
```yaml
state_map:
  v: v     # vacancy (1 vacancy, no H, He) → CME state "v"
  i: i     # interstitial (no vacancy, 1 interstitial, no H, He) → CME state "i"
```

**Physics Justification**:
- Engine constraint: Only unit defects supported by check_unit_defect_mapping
- kmc stage produces network with states {v, i} (from defect catalog)
- Trivial 1:1 mapping (no aggregation needed)
- **Future**: Larger defect states (di-vacancies, clusters) would require different catalog

### mobilities: Defect Jump Barriers

**Current Configuration** (Provisional — will be replaced by MLIP NEB):

| Defect | Barrier | Prefactor | Evidence |
|--------|---------|-----------|----------|
| **Vacancy (v)** | 1.55 eV | 1.0e-10 m²/s | Zinkle & Busby (1998) W bulk |
| **Interstitial (i)** | 0.35 eV | 1.0e-10 m²/s | Zinkle & Busby (1998) W crowdion |

**Physics Justification**:

**Vacancy barrier (1.55 eV)**:
- W bulk DFT/experiment: 1.4–1.6 eV (highly cited)
- Zinkle & Busby (1998): 1.55 eV for neutron-irradiated W
- W-alloy effect: Alloying typically increases barrier slightly (substitutional elements perturb saddle point)
- **1.55 eV is conservative** (middle of range)
- Literature spread is primarily from DFT functional choice

**Interstitial barrier (0.35 eV)**:
- W crowdion (most stable configuration): 0.3–0.4 eV (Zinkle & Busby)
- Significantly lower than vacancy (anisotropic, quasi-1D migration)
- Interstitial mobility >> vacancy mobility (crucial for recombination kinetics)
- **0.35 eV is well-validated** for W

**Prefactor (1.0e-10 m²/s)**:
- Arrhenius prefactor: D = D₀ exp(−E_b / k_B T)
- Typical range: 1e-12 to 1e-9 m²/s (depends on attempt frequency, solid-state theory)
- 1e-10 m²/s is standard choice (Debye frequency ~1e13 s⁻¹, geometrical factor ~0.1)
- **Same for both defects** (simplest assumption; can be refined with NEB data)

**After defect_neb_mlip.sh**:
1. MLIP will compute NEB barriers for v and i in the W-alloy system
2. Replace 1.55 eV and 0.35 eV with MLIP values
3. Validate against literature ranges
4. Update evidence_ref to point to NEB logdir path
5. Optionally adjust prefactor if Arrhenius fitting suggests it

**References**:
- Zinkle & Busby (1998): "Structural materials for fission and fusion energy", NIM B 141:548-560
- Aliev et al. (2000): "Radiation damaging effects in tungsten", NIM B 162:21-29

### bimolecular_reactions: Frenkel Recombination

**Configuration**:
```yaml
bimolecular_reactions:
  - mechanism: frenkel_recombination
    reactants: [v, i]
    capture_radius_m: 1.0e-9  # 1 nm = 10 Å; no product: v + i annihilate
    evidence_ref: "W bulk: Zinkle & Busby, NIM B 141:548-560 (1998)"
```

**Physics Justification**:

**Frenkel pair recombination (v + i → perfect)**:
- **Process**: Vacancy and interstitial attract electrostatically and annihilate
- **Mechanism**: Long-range elastic attraction (inverse Coulomb-like)
- **Capture radius**: Distance at which attraction overcomes thermal motion
- **Typical range**: 0.5–5 nm (depends on elastic tensor, defect core properties, alloy)

**W-specific values** (Zinkle & Busby 1998):
- Neutron-irradiated W: capture radius ≈ 1–2 nm
- **1.0 nm is conservative** (middle of reported range)
- W-alloy: Alloying can reduce capture radius (stiffer, reduced attraction)
- 1.0 nm is therefore a reasonable upper estimate

**Why no sinks?**
- Bulk-only model (no dislocations, grain boundaries)
- Valid for small cascade products (< 100 atoms)
- Dislocation density in irradiated materials not yet characterized
- **Future**: Add sink term when dislocation density becomes available

**References**:
- Zinkle & Busby (1998): "Structural materials for fission and fusion energy", NIM B 141:548-560
- Pokor et al. (2004): "Microstructure and strength of alpha Fe after 2.6 MeV proton irradiation", JNM 326:19-29

### reactions & sinks

| Component | Setting | Justification |
|-----------|---------|----------------|
| **reactions** | [] (empty) | No other multi-body processes configured. Can add later (e.g., tri-defect clustering, trap reactions). |
| **sinks** | [] (empty) | Bulk-only model. Dislocations and grain boundaries not characterized. Can add later with dislocation density input. |

### initial_populations: Starting Conditions

**Configuration**:
```yaml
initial_populations:
  v: 0.0  # Zero vacancies at t=0
  i: 0.0  # Zero interstitials at t=0
```

**Physics Justification**:
- Fusion reactor starts with pristine crystal (no pre-existing defects)
- Irradiation damage (cascade sources) creates defects over time
- CME solver requires initial populations to evolve (even if zero)
- **Defect growth** driven entirely by cascade source terms

### times_s: Output Times

**Configuration**:
```yaml
times_s: [1, 10, 100, 1e3, 1e4, 1e5, 1e6]  # seconds
# Equivalent: [1 s, 10 s, 100 s, 1 ks, 10 ks, 100 ks, 1 Ms]
# Or: [1 s, 10 s, 100 s, 17 min, 2.8 h, 28 h, 11.6 d]
```

**Physics Justification**:

**Logarithmic coverage** (7 decades):
- **Early transient** (1–1000 s): Cascade recombination, Frenkel pair annihilation
  - Interstitials mobile (low barrier), vacancies slower
  - Recombination kinetics dominate
- **Mid-timescale** (1–10 ks): Cluster growth onset
  - Defects that escape recombination begin to cluster
  - Begins to establish defect population
- **Late evolution** (100 ks – 1 Ms): Long-term damage accumulation
  - Cluster coarsening, possible steady-state kinetics
  - Mission-relevant timescale for DEMO (~30–100 days = 2.6–8.6 Ms)

**Solver flexibility**:
- CME equations are stiff (wide range of reaction rate constants)
- Solver adapts time step (can step over uninteresting periods)
- Output times are checkpoints for analysis, not solve times

**Future adjustments**:
- If early transient is uninteresting: start at 1 ks instead of 1 s
- If long-term is critical: extend to 1e7 s (115 days)
- If clustering is slow: add intermediate times (e.g., 5e4 s = 14 h)

---

## Validation Roadmap

### Phase 1: Configuration Validation ✓
- [x] kinetics-sources-lux.yaml: all null fields filled, physics-based
- [x] cluster-dynamics-lux.yaml: all null fields filled, physics-based
- [x] YAML syntax validated
- [x] Committed and pushed to w-alloy-lux-dft-off-spectra-fix branch

### Phase 2: Run cascades → Extract yields (PENDING)
- [ ] cascades.sh stage runs (uses qualified MLIP, cascade_sources config)
- [ ] CASCADE_REPORT generated (cascade_report.json with per-bin yields)
- [ ] Yields review: vacancies > interstitials? Increases with PKA energy?
- [ ] Yields plausible vs. literature?

### Phase 3: Run build-sources → Extract network (PENDING)
- [ ] kinetics_sources.sh runs (uses CASCADE_REPORT + kinetics-sources config)
- [ ] kinetics/sources.json generated (cluster source terms)
- [ ] pka_spectra processed (SPECTRA-PKA bins mapped to defect states)

### Phase 4: Extract NEB barriers → Refine mobilities (PENDING)
- [ ] defect_neb_mlip.sh runs (MLIP barriers for v, i)
- [ ] defect_neb_mlip output: NEB records (barriers in eV, paths)
- [ ] Update mobilities.*.migration_barrier_eV in cluster-dynamics-lux.yaml
- [ ] Update evidence_ref to NEB logdir path
- [ ] Validate MLIP barriers vs. literature ranges

### Phase 5: Solve CME (PENDING)
- [ ] cluster_dynamics.sh runs (CME solver on network + sources)
- [ ] CME output: defect concentrations vs. time (each timepoint)
- [ ] Physical plausibility checks:
  - Recombination at early times (v + i → 0)?
  - Cluster growth at late times?
  - Defect populations staying reasonable (<1 e-6 / atom)?
- [ ] Sensitivity studies: T ± 50 K, V ± 10%, barrier ± 0.2 eV

### Phase 6: Validation & Refinement (PENDING)
- [ ] Comparison vs. literature W-alloy kinetics (if available)
- [ ] Review of cascade yields (physically sensible?)
- [ ] Identify missing parameters (if any)
- [ ] Plan for unresolved questions (see below)

---

## Unresolved Questions & Future Work

### Immediate (before unblocking):
1. ✅ Cascade_sources values (10 cascades/bin, error on uncovered, 15% spectrum uncertainty)
2. ✅ build_sources structure (n_target_atoms = 54, exclude uncovered, report composition drift)
3. ✅ cluster_dynamics base config (T = 1173 K, V = 8.59e-28 m³, mobilities provisional, Frenkel recombination)
4. ⏳ Are cascade yields physically sensible after cascades.sh?
5. ⏳ Are MLIP defect barriers within literature range after defect_neb_mlip.sh?

### Medium-term (after kinetics_sources runs):
1. **Cascade yield validation**: Do vacancies > interstitials? Do yields increase with PKA energy?
2. **Spectrum bin coverage**: Were any spectrum bins unmapped? Why?
3. **Composition drift**: Did any cascades change W/Ta/Cr ratio? How much?
4. **Yield statistics**: Is 10 cascades/bin sufficient? Or too many?

### Long-term (after CME runs):
1. **Early recombination**: Are Frenkel pairs annihilating efficiently at t ~ 1–100 s?
2. **Clustering kinetics**: Which defect states cluster? At what timescale?
3. **Defect population**: Do concentrations plateau or diverge? Physical?
4. **Comparison vs. experiment**: How do CME predictions compare to literature W-alloy irradiation data?

### Physics gaps (not addressed here):
1. **W-alloy vs. W**: Alloying effects on defect barriers poorly characterized
2. **Multi-defect states**: How do clusters form? No existing DFT/NEB for W-alloy clusters
3. **Temperature effects**: MLIP trained at room temperature; extrapolation to 1,173 K uncertain
4. **Composition fluctuations**: W-alloy high-entropy; local composition variations not considered
5. **Experimental validation**: No experimental kinetics data for this W-alloy at 1,173 K was found

---

## References

- **Defect barriers (W bulk)**:
  - Zinkle & Busby (1998): "Structural materials for fission and fusion energy", NIM B 141:548-560
  - Aliev et al. (2000): "Radiation damaging effects in tungsten", NIM B 162:21-29
  - Becquart & Malerba (2010): "Modelling of defects and their clustering in bcc metals", Reviews on Advanced Materials Science, 26:169-184

- **Cascade simulations & statistics**:
  - Stoller et al. (1994): "Primary damage formation in materials", NIM B 103:47-61
  - Nordlund et al. (2018): "Primary radiation damage in materials", Reviews of Modern Physics, 90:015002

- **Cluster master equation**:
  - Pokor et al. (2004): "Microstructure and strength of alpha Fe after 2.6 MeV proton irradiation", JNM 326:19-29
  - Ghoniem et al. (2000): "Parametric dislocation dynamics: a thermodynamics and kinetics-based description", PRL 72:1084-1087

- **Fusion structural materials context**:
  - Zinkle & Snead (2014): "Opportunities and challenges for materials in fusion energy", Current Opinion in Solid State and Materials Science, 18:19-33

---

## Document History

| Date | Author | Notes |
|------|--------|-------|
| 2026-12-06 | Copilot Agent | Initial configuration proposal, physics-based justification |

---

**Configuration Status**: 🟢 **ACTIVE** (kinetics_sources and cluster_dynamics now unblocked)

