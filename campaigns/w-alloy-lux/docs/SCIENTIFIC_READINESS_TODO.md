# Scientific Readiness TODO

Last reviewed: 2026-12-16. This is the persistent backlog for the scientific
calibration and integration work discussed during campaign development.

**Overall status: NOT scientifically validated for production phase predictions.**
Implemented code, passing unit tests and synthetic examples do not close the items
below. This document does not grant compute approval, change exploratory execution
policy, or certify an MLIP. The authoritative engine pin is in `campaign.yaml`.

## Tracking Rules

- Keep an item unchecked until its acceptance criteria and evidence are recorded.
- Record evidence using durable artifact paths, model/protocol hashes, job IDs,
  analysis results and the code revision used. A job submission alone is not evidence.
- Record failures and inconclusive outcomes, not just passing examples.
- Assistant work: preparation, code changes, tests, analysis and updating this list
  when work is performed. No background monitoring or future action is implied.
- Compute runs require the existing campaign approval and budget controls.
- Independent review must be performed by a qualified reviewer other than the
  implementer. Do not replace it with a self-declared approval flag.

## Open Items

### MAG-01: Verify Constrained Magnetism on the Actual QE Binary

- [ ] **BLOCKED ON SMALL APPROVED RUN.** Verify a few cases before the full pilot.
- Prepared dataset: workspace-relative
  `runs/magnetic-calibration-pilot-20261215/plan/pilot-plan.json` and
  `runs/magnetic-calibration-pilot-20261215/prepared/` (108 cases).
- Implementation: [magnetic_calibration.py](../stages/magnetic_calibration.py).
- Acceptance: record the binary identity/version and pseudopotential hashes;
  establish requested versus achieved vector-moment semantics; verify whether the
  printed total energy contains the constraint penalty; demonstrate acceptable
  constraint residuals and convergence with constraint strength, k-points and
  cutoffs. Record the penalty subtraction convention and its evidence.
- Keep convention-verification flags false until those checks pass. The trial
  `lambda=0.1 Ry` is not a calibrated value. Keep these cases out of ordinary
  collinear training collection; preserve calibration/validation separation.
- Evidence: none accepted yet. Source inspection and input preparation are not
  runtime verification.
- Next action: prepare a minimal verification subset and a bounded run plan;
  obtain approval before submission.

### MAG-02: Calibrate and Validate the Magnetic Hamiltonian

- [ ] **BLOCKED ON MAG-01 AND NEW REFERENCE DATA.**
- Implementation: [spin_lattice.py](../stages/spin_lattice.py) and
  [continuous_spin.py](../stages/continuous_spin.py).
- Acceptance: define the energy decomposition relative to the existing `mh`
  model; demonstrate that the magnetic energy is not counted twice. Fit onsite,
  exchange and geometry-dependent terms using constrained reference data. Validate
  energies and, where applicable, forces/stresses against independent configurations,
  strains, moment magnitudes and orientations. Report errors and applicability
  ranges for temperature, composition, structure and moment magnitude.
- The current `mh` model is not automatically a spin-independent base potential.
  Do not supply guessed coefficients or silently reuse a magnetic base as one.
- Evidence: no accepted material-specific Hamiltonian calibration/validation.
- Next action: specify the reference decomposition and calibration/holdout design.

### THERMO-01: Produce Comparable, Converged Material Evidence

- [ ] **BLOCKED ON EXPLICIT STUDY DESIGN AND APPROVED CALCULATIONS.**
- Implementations: [prepare_phase_study.py](../stages/prepare_phase_study.py),
  [phonon_convergence.py](../stages/phonon_convergence.py),
  [anharmonic_integration.py](../stages/anharmonic_integration.py),
  [absolute_reference.py](../stages/absolute_reference.py),
  [electronic_free_energy.py](../stages/electronic_free_energy.py), and
  [thermal_shape.py](../stages/thermal_shape.py).
- Acceptance: establish representative alloy compositions/orderings and relevant
  competing phases, including appropriate Hf and Cr references. Use consistent
  model, energy reference, magnetic treatment, nuclear statistics and normalization.
  Establish convergence with cell size, phonon supercell/mesh/displacement,
  timestep, equilibration, sampling length, independent replicas, coupling grid,
  integration direction, reference strength and atomic/moment bounds.
- Electronic corrections require converged DOS normalization and electron count;
  assess fixed-DOS accuracy against selected finite-temperature DFT references.
- Constant-pressure results require temperature-dependent cell-shape and internal
  coordinate convergence, hydrostatic stress checks and bracketed volume minima.
- Evidence: analytic and synthetic implementation tests only; no complete accepted
  alloy/competing-phase free-energy dataset.
- Next action: define a small, fully specified comparison before scaling up.

### ENSEMBLE-01: Establish Weights, Basin Coverage and Normalization

- [ ] **BLOCKED ON ENSEMBLE DESIGN AND VALIDATION.**
- Acceptance: justify configurational and magnetic statistical weights; establish
  finite-size behavior; demonstrate complete, nonoverlapping basin assignments
  wherever absolute basin free energies are combined. Verify permutation counting,
  reference measures and degeneracies. Examine diffusion/basin crossings and use a
  different treatment if the crystalline-basin approximation fails.
- Random seeds, candidate structures, an SQS, and equal sample weights do not by
  themselves define an absolute thermodynamic partition function. Exact small-cell
  enumeration is implemented but does not establish large-alloy convergence.
- Evidence: small synthetic enumeration/normalization tests only.
- Next action: select and justify the configurational free-energy method for the
  intended alloy size and temperature range.

### WORKFLOW-01: Demonstrate a Complete Real Phase Study

- [ ] **BLOCKED ON THE REQUIRED EVIDENCE, PLAN AND APPROVAL.**
- Implementations: [phase_workflow.py](../stages/phase_workflow.py) and
  [phase_free_energy.py](../stages/phase_free_energy.py).
- Acceptance: complete preparation, allocated calculations, collection, scientific
  admission, phase-specific hull uncertainty and final assessment using real
  material data. Exercise interruption/resume, changed-input invalidation,
  output/provenance verification, failure propagation and budget settlement.
- Validate uncertainty covariance and assess systematic model discrepancy and
  missing phases; conditional sampling intervals alone do not cover those errors.
- Evidence: unit tests, failure-injection tests and synthetic end-to-end examples;
  no complete validated real-material demonstration.
- Next action: assemble a pinned workflow plan with explicit outputs, resources,
  validation requirements and an evidence ledger.

### REVIEW-01: Independent Scientific Review

- [ ] **REQUIRES QUALIFIED INDEPENDENT REVIEWER.**
- Acceptance: review partition measures, energy-reference subtraction, classical
  versus quantum consistency, basin/permutation counting, magnetic double-counting,
  convergence evidence, pressure treatment and uncertainty scope. Record reviewer,
  findings, resolutions and the exact evidence hash/revision reviewed.
- Use `phase_free_energy.py --audit-only` to prepare the review manifest, not as
  a substitute for the review itself. Re-review changed evidence or assumptions.
- Evidence: no independent scientific sign-off recorded.
- Next action: generate the audit package once the small study is complete.

### DEPLOY-01: Reconcile Driver Revision and Readiness Claims

- [ ] **REQUIRES CODE/CONFIG REVIEW BEFORE UPDATING A LIVE CAMPAIGN.**
- Acceptance: compare driver, engine pin, model identity and deployed configuration
  against the tested revision; preserve unrelated edits and current calculations.
  Check exploratory-policy behavior and newly required evidence before deployment.
  Record exact revisions and any intentionally unavailable stages.
- Latest pushed fix revision at this review: `1df2d90`. The live driver has not
  been updated by the recent commit/push operations; inspect its actual revision
  rather than assuming it matches. This entry is not permission to switch it.
- Next action: inspect deployment drift after the intended deployment scope is set.

## Completion Record

For each closed item, append its ID, date, code/model/protocol hashes, artifact
paths, validation results, reviewer where required, and remaining limitations.
Reopen items when evidence, model, physics protocol or assumptions change.

No open item is currently closed by the existence of its implementation.