# Radiation transport model (D-T fusion first wall): design choices and sources

**Status: unvalidated.** This documents `config/radiation-transport-lux.yaml`, the OpenMC model that produces the neutron
spectrum for the `radiation_inputs` stage when `RADIATION_SPECTRUM_MODEL=slab`. The campaign default is the 3D sector
spectrum (last sections). The slab is a 1D estimate of the spectrum at a plasma-facing W-alloy armour layer, not a
reactor design. Each choice below states its source and a confidence tag:

- **Sourced**: the value was read in a cited document during this work.
- **Search-snippet**: reported by a literature search; the full document was not opened.
- **Assumption**: my engineering estimate. No source was found; treat it as a parameter to revisit.

## 1. What the model represents

A planar stack along +z, with lateral faces reflective (an infinite 1D stack) and the back face vacuum. A plane isotropic
14.08 MeV source sits 0.5 cm in front of the wall. The flux is tallied in the armour layer on a 61-group grid (1e-5 eV to 20 MeV).

| Layer | Thickness | Material | Basis |
|---|---|---|---|
| vacuum gap + source | 1 cm | none | assumption |
| armour (**tally**) | 2 mm | the W-Ta-Cr-V-Hf-Mo alloy, 16.42 g/cm3 | thickness sourced [2][3]; alloy is the study subject |
| first wall | 20 mm | EUROFER97 88 vol% + He 12 vol% | thickness search-snippet [4]; He fraction assumption |
| blanket | 78 cm | homogenised HCPB: Be 37.9, Li4SiO4 13 (60 % Li-6), EUROFER 11.8, He 37.3 vol% | fractions sourced [1]; 0.8 m total thickness search-snippet [5] |
| vacuum vessel | 30 cm | SS316L(N) 60 vol% + water 40 vol% | composition sourced [1]; thickness and water fraction assumption |

The 2 mm first-wall armour layer is where tungsten sits in the HCPB design [1][2]. Replacing it with the alloy is the point of the study.

## 2. Choices and motivation

**D-T source, 14.08 MeV mono-energetic.** D-T fusion emits 14.1 MeV neutrons. The plasma ion temperature broadens the line by
roughly 0.5 MeV, which does not change the spectrum shape meaningfully. The broadening figure is from my own knowledge and was not
checked against a source.

**Blanket concept: HCPB.** The EU-DEMO studies consider four concepts: HCPB, HCLL, WCLL and DCLL [1]. HCPB is the one with the
most published neutronics data in what I retrieved, and [1] gives its homogenised composition directly. Gilbert et al. [1] report that
the overall spectrum profile in the vacuum-vessel wall does not change between the four concepts, while the absolute flux differs
(about 10x higher for HCLL than for WCLL or HCPB). That comparison is at the vacuum vessel, not the first wall, so it does not by itself
show the armour spectrum is blanket-independent. A WCLL or HCLL variant of this file is the way to test that.

**Homogenised blanket.** Gilbert et al. also use homogenised blanket modules in their MCNP DEMO model [1]. I follow that, so the
model carries no pebble-bed, cooling-plate or manifold detail.

**Li-6 enrichment 60 %.** HCPB uses 60 at% Li-6 [1][6]. The lithium-lead concepts use 90 % [1]. The value is declared with
`isotope_overrides`, so the Li-6/Li-7 split is explicit in the model.

**EUROFER97 composition.** Taken from the weight-percent list in [1] (C 0.12, Mn 0.6, Cr 9.5, V 0.24, Ta 0.14, W 1.2, and traces),
with Fe as the balance. Trace elements at or below 0.01 wt% (P, S, Mo, Cu, Nb, Al, B, Co, As, Sn, Sb, Zr, O) are dropped. The
specification ranges in [7] are consistent with these values. Density 7.8 g/cm3 is a standard figure I did not confirm in a source.

**SS316L(N) composition.** From [1]: C 0.03, Mn 2, Si 0.5, Cr 18, Ni 12.5, Mo 2.7, N 0.08, Cu 0.3, Ti 0.1 wt%, Fe balance. P, S, B, Co,
Nb and Ta (each 0.05 wt% or less) are dropped. Density 7.93 g/cm3 is an assumption.

**Normalisation: 1.05 MW/m2.**
- The EU-DEMO 2018 baseline has 2037 MW fusion power and an average neutron wall loading of 1.05 MW/m2 (search-snippet from KIT
  slides [8]; the WCLL study [9] uses the same pair).
- For HCLL, the 2015 baseline gives a peak of 1.4 MW/m2 at the outboard equatorial module and an average of 1.01 MW/m2 [10].
  Scale `source_rate_per_s` linearly to 1.4 for a worst-case outboard-equatorial estimate.
- For comparison, ITER's average is about 0.57 MW/m2 at 500 MW (search-snippet [11]).
- Unit conversion: one 14.08 MeV neutron carries 2.2559e-12 J. So 1.05 MW/m2 is 4.655e13 n/cm2/s through the wall.
  A plane isotropic source next to the wall sends half its emission forward, so `source_rate_per_s` = 2 x 4.655e13 x 1e4 cm2 =
  9.31e17 n/s. This is my arithmetic, not a published figure. Source strength follows from fusion power: 2037 MW gives 7.2e20 n/s
  (search-snippet [9]).

**Cross sections.** The model uses ENDF/B-VIII.0, which is what the Lux OpenMC build downloaded. FENDL-3.2 is the IAEA reference
library for fusion neutronics [12] and is the better choice; the DEMO studies cited here used FENDL-2.1 with ENDF/B-VII.1 gap-filling [1].
No S(alpha,beta) tables are used; the spectrum is fast.

**Tally in the armour layer.** The PKA calculation needs the flux that reaches the alloy. A 2 mm layer has poor statistics at low
energy; the 14 MeV and fast groups, which drive PKA production, are well resolved (see section 4).

## 3. Isotopics declared once

OpenMC's natural Ta includes Ta-180 (0.012 %), while SPECTRA-PKA's abundance source (`mendeleev`) has only Ta-181. The guard rejects any
mismatch, so the model sets `isotope_overrides: {Ta: {181: 1.0}}`, and the generated SPECTRA-PKA campaign must declare the same.
This needs the engine's `isotope_overrides` and `layered_slab` support (matsim-agents branch `openmc-isotope-overrides`).

## 4. First result and cross-check

With 50,000 particles x 30 batches, the armour-layer flux is 2.7e14 n/cm2/s total and 2.1e14 above 1 MeV, with 1.8e14 in the 14 MeV group. The
statistical error in the low-energy bins is large, up to 100 % in some. Only the fast groups are well converged.

The published HCLL DEMO value for the first 5 cm of the first wall is Phi(E>1 MeV) = 5.8e14 n/cm2/s at the 1.4 MW/m2 peak [10], about
4.1e14 per MW/m2. This model gives about 2.0e14 per MW/m2, roughly a factor of two lower. Likely contributors: the 1D plane source versus a toroidal plasma,
a 2 mm tally layer versus a 5 cm average, and HCPB versus HCLL with its Pb multiplier. I have not isolated which dominates. Treat absolute fluxes as
good to a factor of about two and the shape as indicative.

## 5. Known gaps (in priority order)

1. Layer thicknesses for the first wall, blanket, and vacuum vessel are partly search-snippet or assumption; verify against the HCPB design
   papers [4][5] and replace them.
2. FENDL-3.2 should replace ENDF/B-VIII.0.
3. Run a tritium-breeding-ratio check (published HCPB values are about 1.15 to 1.26 [6]); a 1D model will not reproduce it exactly but should be in the right region.
4. Test the blanket-independence claim with a WCLL variant.
5. Replace the 1D stack with a 3D sector model if absolute fluxes matter.

## References

[1] M. R. Gilbert, T. Eade, C. Bachmann, U. Fischer, N. P. Taylor, *Activation, Decay Heat, and Waste Classification Studies of the
European DEMO Concept*, CCFE-PR(17)08. https://scientific-publications.ukaea.uk/wp-content/uploads/pre-CCFE-PR1708.pdf (read in full).
Sourced: concept volume fractions, Li-6 enrichment, EUROFER and SS316L(N) compositions, 2 mm armour, homogenised modules, FENDL-2.1.

[2] J.-C. Jaboulay et al., *Nuclear Analysis of the HCLL blanket for the European DEMO*, EUROfusion WPBB-CP(16)15569.
https://scipub.euro-fusion.org/wp-content/uploads/eurofusion/WPBBCP16_15569_submitted.pdf (read). Sourced: first wall with a 2 mm tungsten
layer; wall loading and flux values in [10].

[3] Same as [1]: "5 mm tungsten plasma-facing layer (also used for the 2 mm first wall armour)".

[4] The European DEMO HCPB Breeding Blanket: Design Status at the Conclusion of Pre-Concept Design Phase, Preprints 2023.
https://www.preprints.org/manuscript/202304.1098 (could not be opened, HTTP 403). Search-snippet only: 20 mm first wall with a 2 mm graded W/Eurofer97
coating.

[5] G. Federici et al., *An overview of the EU breeding blanket design strategy as an integral part of the DEMO design effort*, WPBB-CPR(18)19350.
https://scipub.euro-fusion.org/wp-content/uploads/eurofusion/WPBBCPR18_19350_submitted-4.pdf (not opened). Search-snippet only: breeding blanket
radial thickness 0.8 m outboard, 0.775 m inboard.

[6] F. A. Hernandez et al., *Overview of the HCPB Research*, WPBB-CPR(17)17877.
https://scipub.euro-fusion.org/wp-content/uploads/eurofusion/WPBBCPR17_17877_submitted-4.pdf (not opened). Search-snippet only: 60 at% Li-6, TBR about 1.15 (short) and 1.26 (long).

[7] EUROFER97 specification ranges, from search results citing the Fusion Engineering and Design materials handbook paper
(https://scientific-publications.ukaea.uk/wp-content/uploads/1-s2.0-S0920379618305556-main.pdf). Not opened.

[8] U. Fischer, *Fusion, Neutronics and Nuclear Data*, KIT, 2018. https://publikationen.bibliothek.kit.edu/1000080143/6496915 (not opened).
Search-snippet only: 2037 MW, 1.05 MW/m2 average wall load.

[9] S. Noce et al., *Nuclear analysis of the Single Module Segment WCLL DEMO*, WPBB-PR(18)21090.
https://scipub.euro-fusion.org/wp-content/uploads/eurofusion/WPBBPR18_21090_submitted.pdf (not opened). Search-snippet only: 7.232e20 n/s; 1.35 MW/m2 outboard peak.

[10] Same as [2], section 4.1 and Table 4 (read): HCLL peak 1.4 MW/m2, average 1.01 MW/m2, first-wall Phi(E>1 MeV) = 5.8e14 n/cm2/s.

[11] ITER wall-loading figures from search results (IAEA "Focus on Fusion", ITER-FEAT overview, OSTI 969021). Search-snippet only.

[12] IAEA Nuclear Data Section, FENDL-3.2c. https://nds.iaea.org/fendl/ (search-snippet).

## Campaign default: transported 3D sector spectrum (engine `docs/external/fusion-neutronics-model.md`)

`radiation_inputs` takes the spectrum of the generic EU-DEMO-class 22.5° sector from stage `demo_sector_transport`
(`${OUTPUT_DIR}/radiation/demo-sector/neutron-spectrum.json`) and exits 3 if it is absent. `NEUTRON_SPECTRUM_FILE` still
overrides it, and `RADIATION_SPECTRUM_MODEL=slab` selects the layered slab above. The sector model is
(CadQuery -> DAGMC -> OpenMC, engine commit 59b2a0e1 or later (was f7041c8b before the squash merge of engine PR #137)). Same JSON schema; still `unvalidated`, still generic (HCPB internals
are assumed, see the engine document's verified/assumed table). Run in the engine checkout, Lux, array of 32 seeds x 1M histories:

    DEMO_GEOMETRY=<dir with dagmc.h5m> DEMO_OUT=<dir> OPENMC_DAGMC_ENV=<openmc-dagmc env> \
      sbatch -A <account> deployments/lux/jobs/job-demo-sector-transport-lux.sh
    python3 scripts/neutronics/merge_spectra.py <DEMO_OUT> --out <DEMO_OUT>/neutron-spectrum.json

Result of the first run (2026-12-04): 32 seeds, 0 lost particles, mean TBR 1.436 (100 % coverage, overestimate), first-wall flux
about 5e14 n/cm2/s. Use with `NEUTRON_SPECTRUM_FILE=<DEMO_OUT>/neutron-spectrum.json bash stages/radiation_inputs.sh`; the
spectrum SHA-256 is then recorded with the cascade provenance (`spectrum_sha256`).

### Completed Lux artifact (2026-12-08)

The geometry and 3D transport are already built and run; do not treat CAD/DAGMC setup or the 3D calculation as an open
prerequisite. Durable artifacts are in `DarioDemo/walloy-run-pka/radiation/demo-sector/`:

| Artifact | SHA-256 | Evidence |
| --- | --- | --- |
| `geometry/dagmc.h5m` | `8b3a7a30cc5c6fbec69a601d3e1e75752aca5319a75957d117048855d5c91985` | DAGMC geometry used by the transport. |
| `geometry/geometry.json` | `d8973844d9b5e5bd941385ad2a04b1315594b9b81830ce91e85d74bcea39b182` | 22.5-degree sector; R0=9 m, a=2.903 m, HCPB layers; geometry/source metadata. |
| `neutron-spectrum.json` | `60ac73e549ad104166d3b2349e3433ff0fbc4eeef055bec0034cf59e78e2f426` | OpenMC 0.15.3, ENDF/B-VIII.0, 32 merged seeds, 32,000,000 histories, 50 batches; includes geometry and statepoint hashes. |

The downstream SPECTRA-PKA run is also present under `DarioDemo/walloy-run-pka/radiation/`: the reaction-labelled,
cascade-ready and elastic PKA spectra were generated. The run record (`walloy-run-pka/logs/spectra-pka-run.json`) says
`STRUCTURALLY_VALID` and `numerical_validation: NOT_VALIDATED`; the elastic spectrum notes also mark numerical validation
as NOT_VALIDATED. These are completed workflow artifacts, not a claim that the generic facility model or PKA yields are
experimentally validated. Reuse them with `NEUTRON_SPECTRUM_FILE` / `PKA_SPECTRUM_FILE`, or stage the radiation directory
under the selected campaign `OUTPUT_DIR`; no geometry rebuild is needed.

Cascade input (2026-12-04): `pka_spectra` now also writes `radiation/pka-spectrum.json` (+ `.notes.json`) via `stages/export_pka_spectrum.py`,
the file the `cascades` stage reads. It keeps only recoils of the alloy's own elements (55 of 155 entries) with parent := species; Yb, Zr,
Nb, Ti, ... transmutation daughters and H/He ions are dropped, and capture-product recoils of alloy elements count as displacements.
`cascades.sh` runs the cascade (not only a preview) when `matsim-agents run` is called, so run it on a GPU node, never on a login node;
dispatch needs a passing `mlip_qualification` record (job script pattern: sbatch --gpus=1, no -c, account per campaign).

## Two ways to obtain the PKA spectrum

1. Derive it (default): OpenMC (or `NEUTRON_SPECTRUM_FILE`) gives the neutron spectrum, `radiation_inputs` stages SPECTRA-PKA from the TENDL2023n matrices, `pka_spectra` runs it and writes the cascade-ready files.
2. Supply it: set `PKA_SPECTRUM_FILE=<file>` (an engine `PKASpectrum` JSON, bare or in the `{"channel", "spectrum"}` wrapper). `radiation_inputs` then does nothing, and `pka_spectra` validates the file with the engine models (`stages/import_pka_spectrum.py`) and writes `radiation/pka-spectrum-reaction.json` and `pka-spectrum-cascade.json` with the same yield identity, plus `pka-spectrum-supplied.notes.json` (source SHA-256, entries, validation status). Neither SPECTRA-PKA nor OpenMC is needed.

A supplied spectrum must carry a `product_kind` on every entry (the labels the engine's `select_products` writes), cover exactly the six campaign elements (the engine requires fractions that sum to 1), use MeV bins and non-negative rates. Its numbers are only as good as their source: record that source in the file's `provenance`. The elastic-only `radiation/pka-spectrum.json` is not written, so the cascade stage needs an engine that samples the labelled file (the pin does).
