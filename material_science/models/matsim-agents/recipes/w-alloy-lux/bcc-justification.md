# Why a BCC lattice for the W-Ta-Cr-V-Hf-Mo alloy, and what is not yet shown

Replaces any argument of the form "BCC has the highest symmetry". That argument is wrong and must not be used.

## What does not support BCC

- BCC and FCC have the same cubic point group (O_h, 48 operations). The space groups differ (Im-3m and Fm-3m), but
  neither lattice is "more symmetric", and FCC and HCP are denser packings. Symmetry says nothing about which
  structure the alloy takes.

## What does support BCC (citation status given per item)

- 5 of the 6 elements are BCC in their ground state (W, Ta, Cr, V, Mo). W is 62.5 % of the sites. Hf is 3.1 % of the
  sites and is hcp at low temperature (bcc above its alpha-beta transition, about 2,000 K; bcc Hf is dynamically unstable at 0 K). Citation NOT yet checked.
- Valence electron concentration of the target composition W 0.625, Ta 0.125, Cr 0.0625, V 0.09375, Hf 0.03125, Mo 0.0625:
  VEC = 3.75 + 0.625 + 0.375 + 0.46875 + 0.125 + 0.375 = 5.72. Guo, Ng, Lu and Liu, J. Appl. Phys. 109,
  103505 (2011), doi:10.1063/1.3587228 (checked against the paper): BCC is stable for VEC < 6.87, FCC+BCC for
  6.87 <= VEC < 8.0, FCC for VEC >= 8.0. Caveats stated by the paper: the thresholds come from as-cast,
  near-equiatomic high-entropy alloys, exceptions exist, and the paper says applicability to alloys dominated by
  one or two elements "awaits further analysis". This target (62.5 % W) is far from equiatomic, so VEC 5.72 is
  consistent with BCC and far below 6.87, but it is supporting evidence, not proof. The same paper uses a mixing
  enthalpy between about -5 and +5 kJ/mol as the window for solid solutions rather than compounds (relevant to
  the Laves risk below; not evaluated here).
- At high temperature, vibrational (phonon) entropy favours BCC, which is why Hf, Ti and Zr are bcc near melting.
  (General textbook statement, no specific citation checked.)
  The campaign does not compute this: its hull energies are 0 K static plus an ideal configurational entropy.

## What is NOT shown, the risks the BCC choice leaves open

| Risk | Why it matters | Status in the campaign |
|---|---|---|
| Laves phases (Cr-Hf, Cr-Ta, V-Hf) and A15 | Cr and V with large Hf and Ta atoms form Laves phases in the known binary systems; embrittling | `competing_phases` stage (MLIP screen, fixed prototype set, 0 K) |
| W-Cr miscibility gap, Cr segregation | W-Cr has a miscibility gap at low temperature; Cr is 6 % of the sites | Partly: the `competing_phases` target is a RANDOM arrangement; no check that it is stable against W-rich/Cr-rich separation |
| W-Re-Os sigma and chi precipitation | Transmutation raises Re and Os; W-Re forms sigma/chi in irradiated W | `competing_phases` Re/Os-doped targets (1.6 and 4.7 at.% in a 128-site cell); `transmutation_timeline` gives the Re/Os level versus time from an OpenMC inventory (not run) |
| Radiation-induced segregation and radiation-enhanced diffusion | Defect fluxes move solutes to sinks and speed up ordering/precipitation, outside the hull | Not covered. The cluster dynamics model has unit defects only |
| Operating temperature | Plasma-facing W armour in a fusion divertor works at roughly 900 to 1,200 degC (1,173 to 1,473 K) at the surface; ductile-operation lower bound after irradiation is 900 to 1,100 degC for pure W and about 600 degC (873 K) for K-doped rolled W; 573 K is the CuCrZr heat-sink / coolant side (upper limit 300 to 350 degC), not the W armour. Source: Terentyev et al., Nucl. Fusion 62, 026045 (2022), doi:10.1088/1741-4326/ac4062 (checked) | The campaign operating point is 1,173 K (900 degC) in `competing-phases-lux.yaml` and `cluster-dynamics-lux.yaml`; the hull is evaluated at 300, 573, 873, 1,173 and 1,473 K. The earlier 573 K choice was an unsupported campaign decision and is replaced |

## Limits of the new screen

- A "stable" verdict means "no lower-energy phase among those generated". Any phase outside the prototype set
  (mu, chi, R, Pt2Mo-type, ordered B2/D0_3, ...) is invisible.
- One MLIP (HydraGNN branch-7 OMat24), no magnetic-state search for Cr, no phonon entropy.
- By design the hull is an MLIP screen. DFT is reserved for adding training data and for the final computational
  validation of the shortlisted result; it is not part of the screen. That final DFT validation has NOT been run,
  so no hull verdict is validated yet.
- Not run on a GPU at the time of writing.
