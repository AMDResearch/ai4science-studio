# MLIP checkpoint to retain for W-alloy work

Status as of 2026-12-04. Source of the findings: engine `docs/hydragnn-stress-and-phonons.md`
(ORNL/matsim-agents #129). Findings are for bcc W, CPU, fp64, `max_neighbours` 80, a coarse 3x3x3 phonon screen.

## Retain

**`model-warmstart-silu-all`** (the node-head fine-tune used for the stress and phonon assessment)

- Checkpoint: `/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/hydragnn-nodehead/omat24-WTa/model-warmstart-silu-all/ft_model.pk`
- `MATSIM_HYDRAGNN_LOGDIR`: that same directory (holds `config.json`, `newhead.json`, `extensivity-gate.json`).
- `ft_model.pk`: 13,309,709 bytes, written 2 Dec 2026, sha256 starting `1fb9c1f43df64ece`.
- Setup: branch-7 `OMat24` head, `unfrozen`, `node_sum` readout, SiLU node head `[128,128]` and SiLU backbone,
  radius 5.0, `max_neighbours` 80. Parent: `multidataset_hpo-BEST6-fp64_epoch_97.pk` at HydraGNN `81d5b883`
  (the `HydraGNN-e4b-frozen-81d5b883` checkout).

Why this one: of the four fine-tunes it has the best energy-volume fit (rms 1.6 meV/atom) and a lattice constant
(3.171 A) closest to PBE (3.184 A). Its readout is extensive (node sum) and SiLU has no kinks.

## It is NOT validated for elasticity, phonons, KMC or QHA

| quantity | warmstart-silu-all | PBE / experiment |
|---|---|---|
| B_EOS / B_Voigt (GPa) | 596 / 821 | 301.6 (PBE), 327.5 (exp) |
| C11 / C12 / C44 (GPa) | 1008 / 728 / 25 | 521 / 195 / 147 (PBE) |
| phonons | imaginary, min -4.5 THz; not linear in displacement | all real |

Root cause per the engine report: the training data has no near-equilibrium or compressed W and no stress labels.
Treat all MLIP-NEB barriers, vibrational prefactors and phonon-derived quantities from this checkpoint as
exploratory. The planned fix is the near-equilibrium QE dataset with stress labels (engine #129 supplement) followed
by a refit with `--stress-weight`. Retain this checkpoint as the baseline to beat, and replace it only when a refit passes the
engine's `scripts/diagnostics/mlip_physics_eval.py`.

## Not for this use

The three fine-tunes below were moved on 2026-12-04 to `runs/hydragnn-nodehead/omat24-WTa/_superseded/` (not deleted).

- `multidataset_hpo-BEST6-fp64_epoch_97.pk` (the parent): graph readout, so energy per atom depends on supercell
  size; imaginary phonons. Use it only as a warm-start source.
- `model-warmstart-long-v2` (ReLU): B about 2758 GPa, far too stiff. `model-frozen-silu-all`: B about 3082 GPa.
- `model-frozen-silu-head`: not in the engine comparison table, so unassessed.
