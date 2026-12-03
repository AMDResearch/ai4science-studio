# E3-QE on Lux: knowledge base

Research/engineering use only. Status date 2026-12-02. Every number cites the file it came from. `env-lux/` means
`examples/active_learning/env-lux/` in matsim-agents; raw data root is
`/lustre/orion/ven136/proj-shared/ashwinaji/ai4science/matsim-eval/` (documented default). Items marked
(unverified) could not be re-checked against a primary file.

---

# PART 1 - WHAT WORKS (validated)

## 1.1 GPU pw.x label qualification (Lux, QE `qe/develop_omp5_76omp-lux-tuned`)

Source: `env-lux/LABEL-QUALIFICATION.md` (branch `wip/qe-label-qualification`, ~46 + ~29 node-hours). All runs were
before the 2026-11-20 QE-tree change, or single-rank-equivalent; the qualification study ran on 1 node, 8 ranks
x 16 threads (see Part 2.1 for why re-running that layout now is slow).

Gate: energy 0.1 eV/atom; force **MAE** 0.02 eV/A (Max, confirmed 2026-11-17/19).

| Material | Verdict | Evidence |
|---|---|---|
| Phosphorene | Qualified | 3 frames (12-16 atoms): dE <= 0.01 meV/atom, dF rms 2.5e-5..7e-5, max <= 2e-4 eV/A vs conv_thr 1e-10 reference |
| Nb-Ta-O | Qualified | 3 frames (28 atoms): dE <= 0.005 meV/atom, dF max <= 7.3e-4 |
| Zn-formate MOF | Qualified | 3 frames (216 atoms): dE 0.00, dF max <= 6.9e-4 |
| BCC refractory | Qualified | 3 frames (128 atoms): dE <= 0.001, dF max <= 3.4e-4 |
| LiFePO4 (+U 5.3 eV Fe 3d) | NOT qualified for force 0.02 | SCF floor ~3e-4 Ry (GPU and CPU `qe/7.13.0-afar-23.2.1` agree); 112-atom f0020 pilot vs 5e-4 run: dE 6.22 meV/atom, dF rms 0.081, max 0.295; 28-atom f0019 same basin MAE 0.006 (rms 0.013) but different Hubbard states give MAE 0.058-0.118 |
| FCC Cantor | NOT qualified | f0021/f0000 pilot vs conv 1e-3: rms 0.110-0.116, max 0.42-0.47; floor ~5e-4..1e-3 Ry; f0010 has no converged reference (299 iterations) |

Energy is fine everywhere (worst 6.2 meV/atom vs 100 gate). Earlier note "28-atom f0019 likely passes MAE" is
**superseded** by round 2 (state dependence). Failed strategies: beta 0.1, local-TF alone, `ppcg` (removed in
this QE), `OMP_TARGET_OFFLOAD=DISABLED` (core dump). Closest: `diago_full_acc` (1.5e-5 Ry on f0019).

## 1.2 Density-based k-mesh and the 0.07 1/A phosphorene result

Source: `env-lux/KMESH-PHOSPHORENE.md` (branch `wip/qe-kmesh-density`, 2.2 node-hours).
- Code: `QEBackendConfig.kpoint_spacing_inv_A` (exclusive with `kpts`, `n_i = round(2*pi*|b_i|/spacing)`,
  0 = Gamma-only axis), `env-lux/kdensity.sh`, `KDENSITY=1` in `scripts/sbatch_e3_qe_reference.sh`.
- Max's fixed 7x5x1 is **not** converged: 2-atom cell 12.2 meV/atom (16 meV/A rms), 4-atom black 23.5-23.8
  meV/atom (156-168 meV/A), 16-atom black 0.46 meV/atom but 55 meV/A; fine only for the 12-atom blue cell.
- Spacing 0.272 1/A (3x2x1 etc.) is too coarse: up to 8 meV/atom, 360 meV/A.
- Recommendation `E3_QE_KPOINT_SPACING='[0.07, 0.07, 0]'` (in-plane, Gamma-only along vacuum): <1 meV/atom on all
  6 frames; black-phosphorene force noise 10-16 meV/A remains even at 0.035. Cost per label: 0.272 ~30 s, 0.1
  ~100 s, 0.07 ~150-200 s (about 6x vs 0.272), 0.05 ~300-360 s.
- Relabel result on other materials (from memory note, not re-verified): LiFePO4 6/32 frames changed (|dE| max
  6 meV/atom), phosphorene 24/32 changed at 0.272 (|dE| max 26 meV/atom) - those 24 must be redone at 0.07; other
  four materials unchanged. Output `e3-qe-lux-inputs/validation-kdens/`.

## 1.3 Cutoff and vacuum convergence

Source: `env-lux/CONVERGENCE-TESTS.md` (branch `wip/qe-convergence-tests`, b8045b5). One frame/material, cutoffs x1.2:
phosphorene converged (dE -0.82 meV/atom, dF max 0.0014); BCC forces converged (0.0005), absolute E -1.5;
Nb-Ta-O forces 0.008 (E -5.66); Zn-MOF 0.012 (E -6.28); FCC dF max 0.082 / rms 0.018 and LiFePO4-28 0.126 / 0.034,
LiFePO4-112 0.119 / 0.023 not converged. x1.2 costs ~15% more wall. Vacuum converged: c = 15/25/30 A vs 20.24 A
within 0.003 meV/atom, 0.0004 eV/A. 1.0x controls reproduce baseline bit-for-bit. Absolute-energy shifts are a
near-constant offset; whether relative energies are <1 meV/atom needs the blocked second-frame test (2.5).
Max's plan (2026-11-25): phosphorene safe; raise cutoffs only for magnetic systems if 1.2x plateaus.

## 1.4 Magnetic SCF recipes

Source: `env-lux/LABEL-QUALIFICATION.md` round 2; `REFERENCE-INPUTS.md`.
- **FCC Cantor**: `conv_thr=1e-3`, `mixing_beta 0.05-0.1`, `mixing_ndim 20`, `diago_full_acc=.true.`,
  `electron_maxstep 300`, mv smearing 0.01 Ry. Converges in 64-70 iterations (~1 h/node), force MAE vs pilot
  0.065-0.069, tighter runs agree at 0.021-0.031 (at the gate). Floor ~5e-4 Ry; nothing tighter converged.
  Magnetization drifts with tightening (pilot 54.6 -> 56.6 muB total). Status: recipe validated, **relabel
  pending** (2.6).
- **LiFePO4 +U**: ceiling conv_thr 3e-4..5e-4; `occupations='fixed'`, `tot_magnetization=16`,
  `mixing_mode='local-TF'`, beta 0.1, ndim 20, `diago_full_acc` converged in 23 it (f0019) / 88 it (f0024),
  0.2-0.5 h per node. Total/abs moment 16.00/16.04-16.05 stable in all variants; the stall is in Hubbard
  occupations (without +U, converges to 9e-9 Ry in 39 it). Different mixers land in metastable states 4-9
  meV/atom apart (forces differ MAE 0.06-0.12). State selection is untried (2.6).
- Pilot-only SCF used in the 64-structure pilot (OK per Max for pilot): LiFePO4 conv_thr 2e-3; FCC beta 0.1,
  ndim 12, maxstep 300, conv_thr 5e-3; BCC beta 0.1/ndim 12. FM starts only (Cr/Mn are AFM in reality).
- Per-frame timeouts: 1800 s is too short for 112/128-atom cells (9000-15000 s observed); set 14400 s for LiFePO4 and
  FCC, 7200 s for BCC (`PILOT-BUDGET.md`).

## 1.5 Pilot reporting scripts

Branch `wip/qe-pilot-reporting` (35a662e; 6 new tests passed, existing suites could not run - Lux venv has no pytest).
- `scripts/e3_qe_pilot_report.py RUN_DIR...` writes markdown + JSON: per material/round attempted vs successful
  labels, failure classes (SCF not converged, timeout, no output, parse failed, other), wall time, node-hours,
  total/abs magnetization, protocol tag, Hubbard U/projector, conv_thr, k-mesh; warns on loose conv_thr and on mixed
  PBE/PBE+U.
- `qe.py` parses final total/absolute/per-site magnetization; each label gets `label-metadata.json`; moments are carried
  into extxyz training data. `dft.qe.spin_configuration` (`E3_QE_SPIN_CONFIGURATION`) allows per-species/per-site
  starting magnetization for AFM; real AFM site sets for LiFePO4/Cantor still need deriving.
- `scripts/e3_qe_label_qualification.py`, `e3_qe_ref_sweep.py`, `e3_qe_force_compare.py`, `e3_qe_convergence.py`
  (with `followup` subcommand), `e3_qe_timing_report.py`, `e3_qe_validation_parents.py`.
- Leakage check `datasets/parent_leakage.py` (`MATSIM_PARENT_LEAKAGE=warn|fail|off`, default warn): validation
  sets for three materials share parents with the AL pool (per memory note, 289561f), so validation-based
  promotion results are optimistic for them (which three: unverified here - read the sidecars
  `validation-<m>.parents.json`).

## 1.6 Resource-pool / placement lessons (pilot job failures 2026-11-18..25)

1. `pool 'dft' max_concurrent=16 exceeds its 8 job group(s) of 1 node(s)`: on 8 nodes there are 8 one-node
   groups; set dft `max_concurrent` to 8 (two waves for 16 labels) or request 16 nodes (`PILOT-BUDGET.md`
   recommends 16 nodes for one-wave).
2. `pool 'mlip' is placed on slurm-node-0, but this process runs on <node>`: the container lacked `scontrol`, so
   `_expand_slurm_nodelist` fell back to a placeholder. Fix: bind host `/usr/bin/scontrol` (and `srun`,
   `/usr/lib64/slurm`, `/run/munge`) into Apptainer. Other host tools (`squeue`, `sacct`) from inside the container
   are untested.
3. `MACE_ARTIFACT_DIR must identify the frozen E3-MLIP model cache`: export it and pass into container + geometry
   subprocess.
4. A stale run dir blocks resume; the wrapper moves it aside (never deletes) only if it holds no completed labels
   or iterations.
5. Geometry code requires exactly 64 workers at 4 workers per node by default (`production.py` constants);
   `MATSIM_E3_GPUS_PER_NODE=8` overrides this (default 4). Geometry deadlines: 300 s per task, 1800 s per round,
   15 min worker startup. A label exceeding `timeout_sec` fails and `loop.fail_fast: true` stops the run; the
   retry-with-doubled-timeout rule is not used by this loop (`PILOT-BUDGET.md`).
6. Health gate before QE (single-rank frame, ~17 s) stopped two 8-node jobs cheaply.
7. Budget (assumed, not measured for geometry/training): 16 nodes per material; phosphorene ~48 node-h, Zn-MOF ~48,
   Nb-Ta-O ~56, BCC ~64, FCC ~192, LiFePO4 ~192 (`PILOT-BUDGET.md`). Measured median label wall (1 node):
   phosphorene 0.6 min, Zn-MOF 7.3, Nb-Ta-O 12.5, BCC 18, FCC 64 (max 154), LiFePO4 10 (28 atoms) / 117 (112 atoms).
   Lux MI355X nodes are much larger than Perlmutter A100 nodes: resize pools from measured times.

## 1.7 W-alloy campaign prep (separate campaign)

Source `walloy-prep/SUMMARY.md` (branch `wip/w-alloy-lux`, 7fd8e44; nothing submitted). Success parse: whole
`pw.out` has `convergence has been achieved` AND `JOB DONE` (Lux exits 134). 8 ranks x 16 threads/node with
`qe-gpu-bind`, `--mpi=pmix`, `--cpu-bind=none` - this layout is **affected by Part 2.1**; use the single-rank
packing instead. Estimates (not measured): k-conv 23-38 node-h, one 1,024-atom SCF 80-600 node-h. Blockers: pslibrary
1.0.0 UPFs not on Lux, QoS limits, 1,024-atom QE memory/time unmeasured, >24 h restart plan.

---

# PART 2 - PENDING ISSUES AND LINGERING WORK

Format: status / evidence / owner and next action. "Owner: user" means the user (Ashwin) must act; agents must not
contact external parties.

## 2.1 Lux multi-rank pw.x extremely slow since ~2026-11-20/23
- **Status**: open, unresolved. It is **extreme slowness, not a hang** (correction of 2026-11-30).
- **Evidence** (`lux-qe-regression/QUENTARIUS-BUILD-ANALYSIS.md`, `FINDINGS.md`, `UCX-DIAG.md`), phosphorene f0000:
  1 rank 17-23 s (E = -55.97473767 Ry); 2 ranks 153 s (43.5 s with `-nk 2`); 4 ranks `-nk 4` 72 s; 8 ranks not
  done in 780 s (~80-120 s/iteration vs ~1 s single rank). AFAR user build shows the same. Same-node GPU-buffer MPI
  appears to run over rc_verbs/ionic NIC loopback (`UCX ERROR ... modifying QP to RTR` on one node). GPU-buffer
  `osu_allreduce` 8 ranks 295 us at 1 KB vs 10.5 us host. Not the cause: missing libs, Lustre, pseudos, pw.x
  (unchanged 2026-11-12). Two simultaneous changes cannot be separated: 2026-11-20 18:32 QE tree re-staged
  (`qe-gpu-bind` replaced, new `qe-rocrfence` module) and 2026-11-23 compute-node image rebuild.
  Microbench-validated but **not pw.x-validated** launch tweaks: `UCX_RNDV_THRESH=0`, `coll_ucc_enable=0`,
  `--gres-flags=allow-task-sharing --gpus-per-task=1 --gpu-bind=closest` (no improvement of 2-rank pw.x).
- **Workaround**: 8 independent single-rank pw.x per node (`ROCR_VISIBLE_DEVICES=i`, 16-128 threads, ~21 s/frame,
  ~8 frames per 25 s), or `-nk N` with <=4 ranks/node. The pilot wrapper sets `QE_SINGLE_RANK=1` (1 rank x 16 threads,
  one label per node - it does **not** yet pack 8 per node; implementing 8-per-node packing for the 16
  labels/iteration is a next step). Allow >=15 min before calling multi-rank hung.
- **Owner/next**: user escalates to Quentarius Moore (QE owner) and OLCF (agents must not). Questions listed in
  `QUENTARIUS-BUILD-ANALYSIS.md`: (1) pre-2026-11-20 `qe-gpu-bind` + module env (UCX_*, HSA_*, ROCR_*, OMPI_MCA_*, OMP_*)
  and the exact launch line of the AUSURF112 validation; (2) what `qe-rocrfence` should set; (3) validated on ROCm 7.14.0 or
  7.2.4 userspace; (4) OLCF: did the 2026-11-23 image change amdgpu IPC/SDMA, ionic RC loopback or `/opt/rocm-default`
  (now 7.14.0), is the node with QP timeouts healthy; (5) is the `--enable-debug` Open MPI 5.0.10 intentional,
  can a release build be provided. Untested cheap options: `UCX_TLS` without rc_verbs, `HSA_ENABLE_SDMA=0` full length,
  ROCm 7.14.0 stack, `pml=ob1` with a non-GPU-aware pw.x.

## 2.2 `qe-gpu-bind` replaced by a no-op (2026-11-20 18:32)
- **Status**: open; local stand-in does not help. **Evidence**: the shared `proj-shared/qe/76omp-bf7acca2/bin/qe-gpu-bind`
  is 22 bytes (`exec "$@"`); stand-in `deployments/lux/launchers/qe-gpu-bind-local.sh`
  (`ROCR_VISIBLE_DEVICES = local_rank mod 8`, branch `wip/qe-convergence-tests`) gave no speedup (FINDINGS.md).
  The original contents are unknown (overwritten, no copy found).
- **Impact**: any QE result produced after 2026-11-20 18:32 is suspect: the cutoff x1.4 / second-frame follow-ups, the
  pilot attempts, and magnetic SCF round 2 if run after that time (round 2 timing not verified - check mtimes of
  `qualification-ref/`). Results before Nov 20 are fine.
- **Next**: guard `wc -c` before every QE job; add the guard to W-alloy launchers; recheck suspect results.

## 2.3 Phosphorene 64-structure pilot stopped on ScientificCapacityError (twice)
- **Status**: stopped. **Evidence**: jobs 448418 and 448445 (`pilot-phos-logs/pilot-448418.out`, `...448445.out`,
  both 2026-11-30): QE smoke passed (17.12 s, 16.75 s), then
  `ScientificCapacityError: finite generation-action capacity exceeded by 25c1bb34540489d1: shared group
  phosphorene-small-reconstruction-black-phosphorene:4, requested 5, remaining 1`, `DRIVER_EXIT=1`. Protocol wrote
  `allocation-rejected.json` (`requires_new_policy_decision: true`). A user-authorized **one-time re-draw** (pilot-only
  deviation from one-call-per-round) was already spent on the second job; no further draw is authorized.
- **Not yet inspected**: the action catalog / capacity limits behind that group.
- **Next**: (a) inspect the generation catalog and prompt to see whether the limit (4 for this group) is stated to the
  LLM; (b) ask Max whether to raise capacity, change the prompt, or treat the over-request as a finding; (c) get user
  approval before any resubmit. The LLM over-requested on its first call: a real result about the proposal step.
  Pilot results doc must note the single-rank QE caveat and the unconverged 7x5x1 mesh.

## 2.4 Pilot mesh unconverged
- Fixed 7x5x1 (consistent with `validation-phosphorene.extxyz`) is the pilot setting only; converged mesh is 0.07 1/A
  (1.2). Decision (user, 2026-12-02): the pilot keeps 7x5x1 for workflow verification only; production runs need
  the density mesh (~6x label cost, still cheap for phosphorene). Open: relabel the 24 validation frames at 0.07
  (owner: user + Max).

## 2.5 Max's cutoff follow-ups (BLOCKED by 2.1/2.2)
- (1) FCC Cantor and LiFePO4 at x1.4 (`fcc_cantor-x1.4`, `lifepo4-28-x1.4`, `lifepo4-112-x1.4`) to check the force
  plateau by x1.2; (2) second frame at 1.0x/1.2x for Nb-Ta-O (f0002), Zn-MOF (f0008), LiFePO4-28 (f0019, f0004) to
  confirm relative-energy error < 1 meV/atom. About 17 node-hours once multi-rank works (or rerun single-rank).
  Command recorded in `CONVERGENCE-TESTS.md`. Existing x1.4/`.failed*`/`phosphorene-canary*` outputs are invalid
  (degraded runs, e.g. SCF accuracy ~5 Ry) - do not use. Rule: if x1.2 plateaus, raise cutoffs only for magnetic
  systems (Cantor, LiFePO4), keep SSSP elsewhere, relabel once. Status of the follow-up agent's results after
  2026-11-26: unverified.

## 2.6 Label-quality items
- LiFePO4 Hubbard state selection (starting occupations / `starting_ns_eigenvalue`, quench-and-pick-lowest per frame):
  untried. Also untried: `lda_plus_u_kind=1`, restart-from-converged-density ladders, FCC at x1.2, AFM states.
- FCC relabel at conv_thr 1e-3 with the 1.4 recipe: pending. Cantor/LiFePO4 labels remain flagged "insufficiently
  qualified" until then.
- Manifests/signatures must be regenerated after any k-mesh/cutoff/SCF change (lifepo4, fcc_cantor, bcc_refractory
  mismatches are known; do it once, after settings are final).
- Hold merges of qualification/kmesh/leakage/convergence branches until settings are final (they change method
  signatures); the integration branch consolidates them.

## 2.7 Infrastructure/config items
- Resize Lux pools from measured per-frame times; per-material `timeout_sec`; make 4-workers-per-node constant fully
  configurable (only the env override exists).
- Training trigger `E3_FORCE_ERROR_TOLERANCE` 0.2 eV/A unaddressed by Max; promotion gate is 0.02 (strict: expect "not
  promoted" in pilot; that is a result).
- Lustre badly degraded (30-60 s per metadata op; git commits timed out on 2026-12-02); consider a local /tmp clone.
- Slurm account is a per-job parameter (`ven136` or `csc709`); never hard-code it (TAKEOVER.md 3).
- AI4S relay bearer token was printed into an agent transcript: **user must rotate it**.
- 5000-structure budget tabled until the 64-structure campaign finishes.
- Cofolding and other Studio campaigns are unrelated and tabled.

## 2.8 Scientific caveats on the existing results
FM starts only; Cr/Mn AFM in reality; LiFePO4 PBE+U and Fe elemental reference is plain PBE (MP-style corrections
absent); 32-frame validation sets are not benchmarks; three materials' validation sets leak parents with the AL pool
(warn-only); the Lux LLM differs from Max's Copilot SDK spec (8192-token cap).

## 2.9 Questions for Max
1. Stress criterion: is 1 kbar the intended convergence/relax threshold (pilot uses MLIP FIRE with fmax 0.02 and native
   stress; this was raised in the pilot notes - exact wording unverified, confirm).
2. Signature design: which settings must enter the method signature (cutoff, k-density, conv_thr, U) so relabelling does
   not invalidate manifests?
3. Cr/Mn AFM: which spin patterns for Cantor/LiFePO4 before any physical conclusions?
4. PBE vs PBE+U in `energy_alignment`: one consistent protocol for E3-DFT; how to treat historical VASP PBE E2 data?
5. Distinct-parent validation sets: source of leakage-free frames (e.g. E4 POSCARs, other structural families)?
6. LLM capacity over-request (2.3): change catalog, prompt, or policy?
7. Is a force-MAE of 0.06-0.12 (LiFePO4) / 0.02-0.03 (FCC conv 1e-3) acceptable with a documented error budget, or
   exclude/downweight those forces?
8. Cutoff plan confirmation (2.5) and the 1.0x/1.2x second-frame criterion.
