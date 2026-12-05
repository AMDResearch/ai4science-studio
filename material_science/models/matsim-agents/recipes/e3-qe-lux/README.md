# E3-QE/MACE on Lux (in progress)

Port of the E3-QE/MACE three-iteration active-learning protocol (MACE-OMAT-0
model, Quantum ESPRESSO labels, six materials) to OLCF Lux. The code lives in
the matsim-agents fork `ashwinma/matsim-agents`, branch `feature/lux-qe-preset`
(entry point `python -m benchmarks.e3.qe_active_learning`); this recipe tracks
status only. New Studio campaigns use the pinned, site-layered format in `docs/campaign-layering.md`
(Lux launchers are to move from the fork into Studio). Current status and open questions for review:
[`../../STATUS-e3-lux-for-max.md`](../../STATUS-e3-lux-for-max.md).

Phases: (1) Lux QE preset + launcher, (2) per-material DFT settings from
Max's review, (3) reference inputs (elemental QE references, held-out
validation sets), (4) CPU-only `check`, (5) 5000-structure scale test,
(6) pilot AL run, (7) full 6-material x 3-iteration campaign (needs
allocation approval). Phases 1-2 are done; phase 3 is running.
