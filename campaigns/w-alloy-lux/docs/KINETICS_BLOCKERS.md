# How kinetics_sources and cluster_dynamics Are Gated

> Note (merge of Max's PR #50 branch, 2026-12-07): this document is Max's text. In this branch the engine pin is d48ea6a5 (ORNL main after #166, which contains #159-#165; the 2026-12-07 pin bump from 446a375b: the engine now has material_classification, alloy_elastic, competing_phases, transmutation_timeline, QE FM-collapse detection and the production AL template; those stages are still not runnable here for missing inputs or a missing qualified model, see recipes/w-alloy-lux/README.md), the QE cutoffs are 180/2160 Ry (the owner decision, applied 2026-12-07; unvalidated on our side; dft_128atom_test is not a stage, its launcher is kept for hand-run tests), and the launch stack is `lux_srun_pw` / `lux-gpu-bind.sh` with `-npool`. See recipes/w-alloy-lux/README.md.

## TL;DR

**Current status: configured, not blocked.** `config/kinetics-sources-lux.yaml` and `config/cluster-dynamics-lux.yaml` hold no `null` values, and the stages' own check (`stages/kinetics_inputs.py check`) returns 0 on both (see `docs/KINETICS_CONFIGURATION_2026-12-06.md`). The stages still stop on missing upstream outputs (cascade report, PKA spectrum, kmc network) until those stages have run.

The rest of this file describes the gate itself: a stage exits with **status 5** if its config contains a `null` value. The two stages are **exploratory** (not on the MLIP qualification path), so a status 5 stops only them, not the campaign.

---

## What They Do

### kinetics_sources (between cascades → cluster_dynamics)
- **Purpose**: Convert MLIP cascade outputs → cluster source terms (vacancies, interstitials)
- **Input**: Cascade report with per-bin yields + PKA spectrum
- **Output**: `kinetics/sources.json` (source term rates)
- **Engine**: `matsim-agents kinetics build-sources`

### cluster_dynamics (after kmc + kinetics_sources)
- **Purpose**: Solve the cluster master equation (CME) using cascade yields + defect barriers
- **Input**: kinetics network (kmc) + source terms (kinetics_sources)
- **Output**: `cluster-dynamics/` (validate.json or cluster-dynamics.json)
- **Engine**: `matsim-agents kinetics cluster-dynamics`

---

## Why They're Blocked (Exit 5)

Both stage scripts run a validation check:

```bash
# kinetics_sources
kinetics_inputs.py check config/kinetics-sources-lux.yaml build_sources --spectrum ...

# cluster_dynamics
kinetics_inputs.py check config/cluster-dynamics-lux.yaml -
```

These checks find `null` values and exit 5 (intentional, not an error) with a list of missing decisions.

---

## Missing Decisions in kinetics-sources-lux.yaml

### cascade_sources section
How to handle cascade outputs:

| Field | Type | Required? | Example | Meaning |
|-------|------|-----------|---------|---------|
| `observables` | list | ✓ set | `[vacancies, interstitials]` | Which defects to track |
| `minimum_bin_realizations` | int ≥ 2 | ❌ | 10 | Independent cascades per PKA bin for statistics |
| `on_uncovered` | "error" \| "exclude" | ❌ | "error" | Behavior if a spectrum bin has no cascades |
| `spectrum_relative_sigma` | ≥ 0 | ❌ | 0.1 | Relative 1-sigma uncertainty in PKA spectrum |

### build_sources section
How to build the kinetics network from cascades:

| Field | Type | Required? | Example | Meaning |
|-------|------|-----------|---------|---------|
| `on_uncovered` | "error" \| "exclude" \| "hold_nearest" | ❌ | "exclude" | If mapping incomplete: crash, skip, or use nearest |
| `host_daughters` | "error" \| "report_composition_drift" | ❌ | "report_composition_drift" | If cascade changes composition (W/Ta/Cr ratio changes) |
| `spectrum_relative_sigma` | ≥ 0 | ❌ | 0.1 | Relative spectrum uncertainty (consistency check) |
| `defect_sources.vacancies` | ClusterSourceSpec | ❌ | see below | Vacancy state → kinetics mapping |
| `defect_sources.interstitials` | ClusterSourceSpec | ❌ | see below | Interstitial state → kinetics mapping |

**ClusterSourceSpec** = `{state: <ClusterState mapping>, n_target_atoms: int, reservoir: str}`
- `state`: an engine `ClusterState` mapping, not a string label. The unit states are fixed by the engine
  (`check_unit_defect_mapping`): vacancy `{n_vacancies: 1, n_helium: 0, n_hydrogen: 0, environment: bulk}`,
  interstitial `{n_vacancies: 0, n_helium: 0, n_hydrogen: 0, n_interstitials: 1, environment: bulk}`
- `n_target_atoms`: atomic supercell size (must match cluster_dynamics volume_m3)
- `reservoir`: name of the reservoir (e.g., "bulk")

Example:
```yaml
defect_sources:
  vacancies:
    state: {n_vacancies: 1, n_helium: 0, n_hydrogen: 0, environment: bulk}
    n_target_atoms: 54        # 3x3x3 BCC supercell
    reservoir: bulk
  interstitials:
    state: {n_vacancies: 0, n_helium: 0, n_hydrogen: 0, n_interstitials: 1, environment: bulk}
    n_target_atoms: 54
    reservoir: bulk
```

---

## Missing Decisions in cluster-dynamics-lux.yaml

| Field | Type | Required? | Example | Meaning |
|-------|------|-----------|---------|---------|
| `temperature_K` | int | ❌ | 1173 | Solve CME at this T (K); W armour of a high-flux divertor, 900 to 1,200 degC (Terentyev et al., Nucl. Fusion 62, 026045, 2022) |
| `volume_m3` | float | ❌ | 1.84e-29 | Volume of n_target_atoms atoms (must match kinetics_sources) |
| `transition_network.state_map` | dict | ❌ | `{"v": "v", "i": "i"}` | kmc network state → CME state mapping |
| `mobilities` | list | ❌ | see below | Vacancy/interstitial jump barriers + prefactors |
| `bimolecular_reactions` | list | ❌ | see below | Defect interactions (e.g., Frenkel recombination) |
| `reactions` | list | ❌ | [] | Other reactions (3-body, transmutation, etc.) |
| `sinks` | list \| null | ❌ | [] | Dislocations, grain boundaries (empty = bulk only) |
| `initial_populations` | dict | ❌ | `{v: 0, i: 0}` | Starting defect concentrations |
| `times_s` | list | ❌ | `[1, 1e3, 1e6]` | Output times (seconds, log scale over mission duration) |

### temperature_K
Huge impact on defect migration. Plasma-facing W armour: about 900 to 1,200 degC (1,173 to 1,473 K). 573 K is the heat-sink/coolant side, not W.

### volume_m3
**Must match** `n_target_atoms` in kinetics_sources mappings.
Example for 54 W atoms at 8.73 g/cm³:
```
V = 54 atoms × 183.84 g/mol / (8.73 g/cm³ × 1e6 cm³/m³ × 6.022e23 atoms/mol)
  ≈ 1.84e-29 m³
```

### mobilities
Vacancy/interstitial diffusion barriers from NEB records:
```yaml
mobilities:
  - state: v                             # vacancy
    migration_barrier_eV: 1.5            # barrier height
    prefactor_m2_s: 1e-10                # Arrhenius prefactor
    evidence_ref: neb/v-nearest.json     # from defect_neb_mlip or paper
  - state: i
    migration_barrier_eV: 0.8
    prefactor_m2_s: 1e-10
    evidence_ref: neb/i-nearest.json
```

### bimolecular_reactions
Defect-defect interactions:
```yaml
bimolecular_reactions:
  - mechanism: frenkel_recombination
    reactants: [v, i]                    # vacancy + interstitial; no product (both annihilate)
    capture_radius_m: 1e-10              # interaction range
    evidence_ref: NEB or literature      # justification
```

### initial_populations & times_s
```yaml
initial_populations:
  v: 0.0        # start with zero vacancies
  i: 0.0        # start with zero interstitials

times_s:
  - 1            # 1 second
  - 10
  - 100
  - 1000         # 1 ks
  - 1e4          # 10 ks
  - 1e5          # ~28 hours
  - 1e6          # ~11.5 days (mission timescale)
```

---

## Why Are They Exploratory?

### MLIP Qualification Path (✅ Required, non-negotiable)
```
offline_checks → generate_inputs → dft_1024_scf → defect_migration →
finetune → mlip_qualification → host_properties → alloy_sro_mc → 
cascades → defect_catalog → defect_neb_mlip → kmc
```

**Delivers**:
- Qualified MLIP model (passes physics gates: a0, B, Cij, phonons, magnetic moments)
- NEB barriers (defect migration/interaction)
- Full kinetics network (species, transitions, rates)

### Exploratory Post-Network (❌ Optional, never validated)
```
kinetics_sources → cluster_dynamics
```

**Why exploratory**:
- Cascade yields depend on MLIP screening (needs experimental validation)
- CME solvers are notoriously sensitive to parameters (T, volume, mobilities, capture radius)
- No experimental kinetics data for W-alloy to validate results
- User must provide evidence (NEB records, literature) for all kinetics parameters
- Results are qualitative/proof-of-concept only

---

## What If They Stay Blocked?

✅ **Campaign still delivers**:
- Qualified MLIP (passes physics gates)
- Full kinetics network with NEB barriers
- Radiation damage cascades (MLIP-screened)
- Alloy properties (host, SRO, thermal)

❌ **Campaign skips**:
- Cascade yield statistics (cascade_sources)
- Cluster master equation solution (cluster_dynamics)

**This is acceptable** because:
1. Qualified MLIP is the primary deliverable
2. Kinetics network (from NEB alone) is useful standalone
3. Cascade + CME results are exploratory and unvalidated
4. User can run them manually later with better evidence

---

## How to Unblock Them (If Desired Later)

### For kinetics_sources
1. Set `cascade_sources` parameters (how cascades were run):
   - `minimum_bin_realizations`: How many cascades per PKA bin? (e.g., 10)
   - `on_uncovered`: Error on missing bins or exclude? (e.g., "error")
   - `spectrum_relative_sigma`: Spectrum uncertainty? (e.g., 0.1)

2. Set `build_sources.defect_sources` mappings:
   - Vacancies: state="v", n_target_atoms=54, reservoir="bulk"
   - Interstitials: state="i", n_target_atoms=54, reservoir="bulk"

3. Set `build_sources` behavior:
   - `on_uncovered`: "exclude" (skip unmapped bins)
   - `host_daughters`: "report_composition_drift" (log if W/Ta/Cr ratio changes)

### For cluster_dynamics
1. Set `temperature_K`: Operating point (e.g., 1173 K for 900 degC)
2. Set `volume_m3`: Must match n_target_atoms (e.g., 1.84e-29 m³ for 54 atoms)
3. Collect evidence (NEB records from defect_neb_mlip or literature) and fill:
   - `mobilities`: Vacancy/interstitial barriers + prefactors
   - `bimolecular_reactions`: Frenkel recombination capture radius
4. Set `initial_populations`: Starting defect concentrations (usually 0)
5. Set `times_s`: Output times (log scale over mission duration, e.g., 1 s to 1 Ms)

---

## Recommendation

✅ **NOW**: Leave them blocked. Run campaign to `kmc`.

✅ **LATER** (after cascades complete):
1. Review cascade yields (physically sensible?)
2. Gather evidence (literature, NEB) for kinetics parameters
3. Set cascade_sources config (yield statistics)
4. Set cluster_dynamics config (temperature, volume, mobilities)
5. Unblock and run kinetics_sources → cluster_dynamics

This gives you the qualified MLIP now and exploratory kinetics later.

---

## Related Files
- `campaigns/w-alloy-lux/config/kinetics-sources-lux.yaml` — cascade_sources + build_sources config
- `campaigns/w-alloy-lux/config/cluster-dynamics-lux.yaml` — CME solver config
- `campaigns/w-alloy-lux/stages/cascades.sh` — MLIP cascade screening
- `campaigns/w-alloy-lux/stages/defect_neb_mlip.sh` — NEB barrier source
- `campaigns/w-alloy-lux/stages/kmc.sh` — Kinetics network builder
