# Why a BCC lattice for the W-Ta-Cr-V-Hf-Mo alloy, and what is not yet shown

Replaces any argument of the form "BCC has the highest symmetry". That argument is wrong and must not be used.

## What does not support BCC

- BCC and FCC have the same cubic point group (O_h, 48 operations). The space groups differ (Im-3m and Fm-3m), but
  neither lattice is "more symmetric", and FCC and HCP are denser packings. Symmetry says nothing about which
  structure the alloy takes.

## What does support BCC (each item needs a checked citation before it goes into a report)

- 5 of the 6 elements are BCC in their ground state (W, Ta, Cr, V, Mo). W is 62.5 % of the sites. Hf is 3.1 % of the
  sites and is hcp at low temperature (bcc above its alpha-beta transition, about 2,000 K; bcc Hf is dynamically unstable at 0 K).
- Valence electron concentration of the target composition W 0.625, Ta 0.125, Cr 0.0625, V 0.09375, Hf 0.03125, Mo 0.0625:
  VEC = 3.75 + 0.625 + 0.375 + 0.46875 + 0.125 + 0.375 = 5.72. The empirical rule of thumb of Guo et al. (2011) for
  high-entropy alloys puts BCC below a VEC of about 6.87. The rule is empirical and was fitted to other alloys.
- At high temperature, vibrational (phonon) entropy favours BCC, which is why Hf, Ti and Zr are bcc near melting.
  The campaign does not compute this: its hull energies are 0 K static plus an ideal configurational entropy.

## What is NOT shown, the risks the BCC choice leaves open

| Risk | Why it matters | Status in the campaign |
|---|---|---|
| Laves phases (Cr-Hf, Cr-Ta, V-Hf) and A15 | Cr and V with large Hf and Ta atoms form Laves phases in the known binary systems; embrittling | `competing_phases` stage (MLIP screen, fixed prototype set, 0 K) |
| W-Cr miscibility gap, Cr segregation | W-Cr has a miscibility gap at low temperature; Cr is 6 % of the sites | Partly: the `competing_phases` target is a RANDOM arrangement; no check that it is stable against W-rich/Cr-rich separation |
| W-Re-Os sigma and chi precipitation | Transmutation raises Re and Os; W-Re forms sigma/chi in irradiated W | `competing_phases` Re/Os-doped targets (1.6 and 4.7 at.% in a 128-site cell); `transmutation_timeline` gives the Re/Os level versus time from an OpenMC inventory (not run) |
| Radiation-induced segregation and radiation-enhanced diffusion | Defect fluxes move solutes to sinks and speed up ordering/precipitation, outside the hull | Not covered. The cluster dynamics model has unit defects only |
| Operating temperature | `cluster-dynamics-lux.yaml` uses 573 K, probably a coolant temperature; plasma-facing W is roughly 900 to 1,600 K | Open. Confirm the target component; `competing-phases-lux.yaml` has 300 to 1,500 K |

## Limits of the new screen

- A "stable" verdict means "no lower-energy phase among those generated". Any phase outside the prototype set
  (mu, chi, R, Pt2Mo-type, ordered B2/D0_3, ...) is invisible.
- One MLIP (HydraGNN branch-7 OMat24), no DFT validation, no magnetic-state search for Cr, no phonon entropy.
- Not run on a GPU or compared with DFT at the time of writing.
