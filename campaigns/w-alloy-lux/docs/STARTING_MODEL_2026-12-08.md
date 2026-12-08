# Starting model of the W-alloy fine-tunes (owner decision, 2026-12-08)

Every fine-tune of this campaign starts from **fine-tune 1 `mh`**, not directly from HydraGNN branch-7. That covers stage 11 `finetune`, stage `finetune_ensemble` (the ten active-learning members) and the HPO agent. This page records which model that is, where it is kept, and why it was chosen over the 17 others trained the same day.

The model is **not qualified**. It is the initializer of the next fine-tunes. It is not the campaign MLIP. Stage 12 `mlip_qualification` still decides which model every MLIP stage runs, and nothing downstream changes until a model passes it.

## The model

| | |
|---|---|
| Path (read-only) | `runs/hydragnn-finetune-WTaCrVHfMo-k666-e180/training/ft1-models-20261208/lr3e-5-terms__mh/model` |
| `ft_model.pk` sha256 | `e9a197e5f6f76f01b44d3d382e4f5089d4fd1cb3060543b0d2cc4eaaa1c45cc9` |
| Trained by | Lux job 470167, 2026-12-08, one MI355X GPU, 666 s |
| Base | HydraGNN BEST6-fp64 epoch 97, branch-7 (OMat24) kept as the single head |
| Architecture | PaiNN backbone, node-sum readout (head 128 × 128), SiLU in head and backbone, unfrozen (1,836,576 trainable parameters) |
| Magnetism | magnetic 2: moment inputs on Cr (cutoff 4.5 Å, 8 radial channels), moment-size head, induced moments on every site |
| Labels | formation energies against the round-0 QE elemental references (Cr BCC AFM, Hf HCP, W/Ta/V/Mo BCC NM), forces, stress, moments |
| Data | the 1,460 round-0 frames converged on 2026-12-08 (`training/ft1-partial-20261208`, `train.extxyz` sha256 `5adb1688…`, QE method signature `1bc6ed5b…`); 1,314 train / 146 validation (random, seed 0) |
| Settings | lr 3e-5, 150 epochs, batch 8, seed 0, warmup 5 %, gradient clip 10, energy, force, stress and moment weight 1 (normalised loss) |
| Best epoch | 147 of 150 (validation loss 0.0629) |
| Engine | matsim-agents 5e43e110 plus the fixes later merged as ORNL/matsim-agents#171 (evaluation batch index, per-term logging) |

The control initializer is the `ctrl` twin trained beside it (job 470168, magnetic 0, same settings). It lives at `…/ft1-models-20261208/lr3e-5-terms-ctrl__ctrl/model` with sha256 `6cfdf55dc982ffe4…`. A control never starts from a magnetic model (owner rule 2026-12-06).

Both are campaign inputs: `FT_INIT` and `FT_CONTROL_INIT` in `campaign.yaml`. `require_start_model` in `stages/_common.sh` checks the sha256 of either one before any fine-tune is planned. A swapped or edited file stops the stage with exit 8.

## Why this model

Eighteen models were trained on the same data that day. They came from a learning-rate sweep (1e-4, 3e-5, 1e-5, 3e-6) and a loss-weight sweep (force weight 1/3/10 × stress weight 1/3/10). None passes the entry check. The question was therefore which model is the best *starting point*, not which one is qualified.

1. **It trained cleanly, at the documented baseline settings.** Every weight is 1, and lr 3e-5 / 150 epochs is the engine default since #171. Its best epoch is 147 of 150, the final validation loss is 1.00× the best, and the loss fell steadily. Starting the campaign from the baseline settings keeps a single, explainable lineage: later rounds change the data, not an unexplained re-weighting of the loss.

2. **It has the lowest energy and moment errors of every model.** Validation RMSE at the best epoch:

   | Model | Energy (meV/atom) | Forces (eV/Å) | Stress (GPa) | Moments (µB) |
   |---|---|---|---|---|
   | **`mh` (chosen)** | **6.2** | 0.136 | 0.295 | **0.064** |
   | `f10s3` (force 10, stress 3) | 9.0 | 0.085 | 0.242 | 0.076 |
   | `f3s1` (force 3, stress 1) | 7.6 | 0.094 | 0.285 | 0.066 |
   | `ctrl` (magnetic 0) | 11.6 | 0.148 | 0.613 | – |

   Formation energies set the phase stability, the convex hull and the SRO Monte Carlo of the later stages. The moments are what the magnetic-2 model exists for. The force advantage of the re-weighted models is real, but it buys the shear response only partly (point 4) and costs 45 % more energy error.

3. **Its volume behaviour matches QE.** Lattice constant and bulk modulus against the round-0 QE references:

   | | a (Å), model / QE | B (GPa), model / QE |
   |---|---|---|
   | W | 3.1775 / 3.1784 (−0.03 %) | 305 / 303 (+0.5 %) |
   | Mo | 3.1614 / 3.1611 (+0.01 %) | 258 / 259 (−0.2 %) |
   | Ta | 3.3141 / 3.3132 (+0.03 %) | 195 / 195 (−0.4 %) |
   | V | 3.0019 / 3.0023 (−0.01 %) | 184 / 182 (+1.2 %) |
   | Cr (AFM) | 2.8704 / 2.8718 (−0.05 %) | 206 / 181 (+14 %) |
   | Hf (HCP) | 3.1612 / 3.1957 (−1.08 %) | 114 / 108 (+6 %) |

   The control misses Cr by −0.40 % in `a` and +25 % in `B`. This is the measured benefit of the moment inputs on the one magnetic element.

4. **Its weakness is a data gap, and every candidate shares it.** All 18 models get shear at fixed volume wrong. For W, C11 − C12 is 67 GPa against 326 GPa PBE in `mh`, and 133 GPa in the best re-weighted model. All of them fail the phonon and QHA checks, and all of them find Cr and HCP Hf unstable. The loss-weight sweep showed that weighting cannot supply a response the data does not contain (docs/hydragnn-finetune-dataset-protocol.md in the engine, *Fine-tune 1 on the partial round 0*). The fix is strain-only and displacement QE frames, which the next fine-tune adds on top of this model. Starting from a model that over-fits forces through a weight of 10 would carry that choice into every later round, for a gain the new data is meant to provide anyway.

5. **It is reproducible in principle, and the risk is known.** The same settings diverged in a later 8-variant job (470287, variant `f1s1`), so 3e-5 is at the edge of stability. That does not change this model: its weights are fixed and checksummed. It does change how the next fine-tune from it is run: lr 1e-5 or a longer warmup, with a baseline run in the same job. The HPO agent now enforces the same-job baseline and rejects diverged runs.

### Models not chosen

- **`f10s3`** is the best on shear (C11 − C12 at about 40 % of PBE for W, Mo, Ta) and on forces. It was rejected as a start because of its higher energy error and its non-baseline weights (point 4). It stays archived and is the first alternative if the strain data does not close the gap.
- **`ctrl`** has the fewest failed checks, 37, but it has no moment inputs and gets Cr wrong (point 3). The campaign model is magnetic 2 (owner rule 2026-12-06). It is kept as the control initializer.
- **The lr 1e-5 and 3e-6 runs** are under-trained at 150 epochs (validation loss 0.091 and 0.284).
- **1e-4 and the diverged weight variants** have their best epoch at 1–11 of 150. They are not results.

## All fine-tune-1 models are kept

`runs/hydragnn-finetune-WTaCrVHfMo-k666-e180/training/ft1-models-20261208/` holds all 18 trained models, one directory per `<run>__<variant>`. Each directory has:
- the model directory (`ft_model.pk`, `config.json`, `newhead.json`, `energy-convention.json`, source records, `training-reference/`);
- its trainer log (with the per-term lines);
- its physics evaluation and qualification report;
- its per-variant settings and the job output.

The archive is read-only. `SHA256SUMS` lists every file (`sha256sum -c SHA256SUMS`), and `SOURCES.txt` maps each entry to the run directory it came from. The original run directories are untouched.
