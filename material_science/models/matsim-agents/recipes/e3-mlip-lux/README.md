# E3-MLIP phosphorene exploration on Lux (GPU)

Lux-native port of the LLM-guided E3-MLIP campaign documented in the
upstream matsim-agents repo's five-step Perlmutter reproduction guide
(`examples/workflows/e3-mlip-5000-three-iteration-reproduction.txt`,
`work/e3-generation-feasibility-recovery` branch). That guide is this lab's
reference spec; this recipe reuses the same underlying building blocks
(`benchmarks.e3.structure_generation`, `matsim_agents.backends.mlip`,
`matsim_agents.workflows.candidate_registry`) but swaps the Perlmutter-specific
orchestration for Lux-appropriate equivalents.

## Relationship to the upstream protocol

| | Upstream (Perlmutter) | This recipe (Lux) |
|---|---|---|
| Materials | 6 (BCC refractory, FCC Cantor, LiFePO4, phosphorene, Nb-Ta-O, Zn-formate MOF) | 1 (phosphorene only — smallest/fastest, chosen to validate the mechanical pipeline first) |
| Structures/round | 64 (`e3-mlip-production`) or 5,000 (`e3-mlip-collaborator-5000`) | 8 by default (`MATSIM_E3_LUX_STRUCTURES_PER_ROUND`) — **not** a drop-in stand-in for either upstream number; see "Why not 64 yet" below |
| LLM provider | GitHub Copilot SDK (gemini-4-carbon) | muse-spark over this site's Ignite-hosted vLLM proxy (this lab's hard constraint: no self-hosted LLM) |
| LLM token cap | 8,192 (`scientific-objectives.yaml` `llm_guided_configuration`) | 32,768 (this lab's Ignite proxy supports a higher completion-token budget) |
| GPU dispatch | SLURM job array, 64 ranks across 16 Perlmutter nodes × 4 A100 | `MLIPWorkerPool`, one worker process per GPU on a single Lux node (default 8 GPUs) |
| Compute environment | `.venv` (CPU/orchestration) + `.venv-mace` (MACE, per-rank) | single unified Apptainer overlay (ROCm torch + mace-torch/e3nn/dscribe/spglib/pymatgen/langchain-core) — one process, no venv hand-off |
| Resource cap | 768 physical-GPU-hour cap across all 6 materials (6 × 2h × 64 GPUs) | none yet — no Lux-sized budget authorization exists for a production-scale run |
| DFT | **Not part of the protocol at all** — "no training, QE, VASP, or DFT labels"; MLIP-only exploration | Same — DFT is out of scope here too |

Relaxation optimizer settings, cell mask, and the four safety-threshold
nulls (`relative_increase_threshold`, `max_cell_step_strain`,
`max_cell_total_strain`, `stress_tolerance_eV_per_A3`) are copied verbatim
from upstream `production.py`'s `OPTIMIZER_SETTINGS` — this is the one part
of the protocol kept bit-for-bit faithful, since it's what the physics
comparison depends on.

## Why not 64 (or 5,000) structures/round yet

1. **SOAP novelty filtering is cheap, not a blocker** (measured directly
   with the real `soap_descriptor`/`soap_novelty` functions: ~0.001–0.017s
   per descriptor for 4–128 atom structures; novelty comparison against a
   10,000-structure reference pool costs ~0.03s). Ruled out as the limiting
   factor for scaling up.
2. **The upstream 5,000-structure profile's own written feasibility
   caveat** (`e3-mlip-5000-three-iteration-reproduction.txt`): with 64 GPU
   workers, 5,000 tasks require up to 79 sequential task waves; at a
   300-second per-task limit that can exceed 6.5 hours for *one* round,
   against a 30-minute retained round budget. The upstream commit that
   introduced this profile explicitly states "No 5000-structure campaign
   was launched" — it ships the machinery, not a demonstrated result.
3. **relax_cell=True performance issue on Lux — RESOLVED.** With the
   upstream's own `relax_cell=True` + in-plane cell mask, 8 concurrently-
   dispatched candidates used to complete only 4-7 FIRE steps within the
   60s per-task budget and terminate via `"optimization_time_limit"` far
   from convergence (residual forces ~1.5-1.7 eV/Å vs. `fmax=0.02 eV/Å`).
   Finite-difference stress and per-step trajectory I/O were ruled out
   early. Direct per-step instrumentation then showed the cost recurring
   in the post-step property-query block (energy/forces/stress), **in
   sync across all 8 concurrent workers** — which pointed at a shared,
   node-level resource rather than anything in this repo's code. Root
   cause: MIOpen's on-disk JIT kernel cache (a SQLite db) defaults to
   `$HOME/.cache/miopen`, which is NFS-mounted on Lux; under relax_cell's
   per-step MACE edge-padding re-bucketing, 8 processes hammering that
   SQLite db over NFS serialized the whole pool. Forcing
   `MIOPEN_USER_DB_PATH`/`MIOPEN_CUSTOM_CACHE_DIR` onto node-local `/tmp`
   (now wired into `run_e3_mlip_lux.sh`) fixed it outright: the exact
   8-candidate production repro (production `OPTIMIZER_SETTINGS`,
   `relax_cell=True`) went from **0/8 converged in ~117-128s** (all hitting
   `optimization_time_limit`) to **8/8 converged in 29s** (`force_threshold`,
   27-54 steps, max residual force 0.0013-0.0155 eV/Å). An earlier attempt
   to test per-worker cache isolation showed no effect at small (2-worker)
   scale — that test never actually exercised the pathological 8-way NFS
   contention this fix addresses, which is why it looked like a dead end.
4. **Untested multi-node GPU scaling and no Lux-sized budget
   authorization.** The upstream 64-vs-5,000 split is tied to a specific
   Perlmutter 768-GPU-hour allocation; Lux has no equivalent authorization
   for a production-scale run yet.
5. **Generation diversity ceiling at 64 structures/round — RESOLVED.** A
   live run at `MATSIM_E3_LUX_STRUCTURES_PER_ROUND=64` hit
   `GenerationExhausted`: the original single fixed action (black
   phosphorene, `strain=0.02`) tops out at ~13-14 unique structures
   regardless of attempt count, because pymatgen's `StructureMatcher`
   treats most <=2%-strain variants as symmetry-equivalent. Root cause
   confirmed directly: `strain=0.05` (`_random_strain`'s hard max) clears
   the ceiling entirely (100/100 unique vs. "exhausted at 13" at
   `strain=0.02`), and the `reconstruction` operation (collective
   0.04-0.08 Å in-plane displacement) is independently diverse the same
   way. Fixed by replacing the single fixed action with
   `PHOSPHORENE_GENERATION_CATALOG` in `e3_mlip_lux_phosphorene.py` --
   both allotropes (black/blue) x {`strain=0.05`, `reconstruction`},
   mirroring the family/operation breadth upstream `production.py` uses
   for phosphorene -- requesting 25% headroom above
   `structures_per_round` split across the four actions. Verified
   standalone (no GPU/LLM/SLURM): 64/round now reliably yields 80 unique
   candidates (20 per action, all four actions delivering in full); the
   8-default case still works (16 unique, 4 per action).

6. **SOAP novelty retention ceiling (~2/round even with 80+ generated) —
   RESOLVED, per upstream review.** (1) measured descriptor/comparison
   *cost* as cheap; it did not check whether the fixed
   `SOAP_NOVELTY_CUTOFF = 0.0001` this file used was actually the right
   *retention* policy. It wasn't: upstream's real policy (confirmed via
   `benchmarks/e3/run.py`'s `soap_rule_select` and reviewed directly by
   Massimiliano Lupo Pasini) is relative, not absolute — a candidate is a
   duplicate if its novelty is <= 0.05x the generated pool's own median
   nearest-neighbour SOAP distance, not a fixed number. `soap_novelty()`
   itself returns a raw, unthresholded cosine-based distance; a fixed
   absolute cutoff can reject an entire round if the pool's natural
   novelty spread sits below it, which is exactly what was happening at
   64 structures/round (2/80 retained — SOAP distances of 1e-7 to 3e-5,
   effectively duplicates). Fixed by computing the relative threshold
   per round instead. Also widened phosphorene's perturbations per
   reviewed guidance: strain split across a 3-5% range (`black/blue
   strain_lo/hi` actions, was a flat 5%) and `reconstruction`'s collective
   displacement raised to 0.05-0.10 Å (was 0.04-0.08 Å) to match the
   upstream `structure_generation.py` default. Result: 77/84 generated
   candidates retained at 64 structures/round (was 2/84).

With (3), (5), and (6) resolved, raising `MATSIM_E3_LUX_STRUCTURES_PER_ROUND`
past the small default is now a question of (2) and (4) -- round-budget
feasibility at the target scale under the multi-action catalog's real
relaxation/SOAP cost, and getting a Lux-sized compute budget agreed --
rather than a known-broken generation, relaxation, or filtering path.

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `MATSIM_AGENTS_REPO` | Yes | Path to a matsim-agents checkout with `benchmarks/e3/` (`work/e3-generation-feasibility-recovery` branch or later). |
| `MATSIM_SIF` | Yes | ROCm 7.14.1 PyTorch base SIF image. |
| `MATSIM_MACE_OVERLAY` | Yes | Apptainer overlay (`.img`) with `mace-torch`/`e3nn`/`dscribe`/`spglib`/`pymatgen`/`langchain-core` layered on the base SIF's own ROCm torch — see `.cursor/skills/ai4science-studio/reference/rocm.md` for the overlay-build pattern and gotchas (AMD's `_rocm_sdk_libraries` packaging trap, the LangGraph namespace-package `--target` merge trap). |
| `MATSIM_MACE_CHECKPOINT` | Yes | Verified MACE-OMAT-0-medium checkpoint path, sha256 `d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a`. |
| `MATSIM_VLLM_BASE_URL` | Yes | Endpoint base URL of the active binding (Ignite direct URL, e.g. `https://muse-spark.apps.ignite.olcf.ornl.gov/v1`; rendered by `tools/hpc/campaign_launch.sh` from `sites/lux.yaml`). |
| `MATSIM_LLM_MODEL` | Yes | `muse-spark` (or `le-chonk`). |
| `IGNITE_TOKEN` | Yes | Bearer key of the Ignite-hosted model (default muse-spark and ml4 bindings); or `IGNITE_TOKEN_FILE` pointing at a key file when run through the campaign launcher. Never commit; only its length is printed. (`MATSIM_VLLM_API_KEY` is read only for the `custom` binding, e.g. the old login1 proxy.) |
| `MATSIM_E3_LUX_STRUCTURES_PER_ROUND` | No | Candidates generated per round (default 8). |
| `MATSIM_E3_LUX_GPUS` | No | GPU workers for parallel relaxation on one node (default 8). |
| `OUTPUT_DIR` | No | Run output directory; must not already exist. Defaults under `AI4S_OUTPUT_DIR` inside a campaign. |

## Quick start (standalone, inside a Lux GPU allocation)

```bash
export MATSIM_AGENTS_REPO=/path/to/matsim-agents-e3-checkout
export MATSIM_SIF=/path/to/pytorch_rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.12.0.sif
export MATSIM_MACE_OVERLAY=/path/to/mace-overlay.img
export MATSIM_MACE_CHECKPOINT=/path/to/maceomat0mediummodel
export IGNITE_TOKEN="$(cat /path/to/ignite_key)"   # the key of the active binding; never echo it
export MATSIM_LLM_MODEL=muse-spark
export MATSIM_VLLM_BASE_URL=https://muse-spark.apps.ignite.olcf.ornl.gov/v1   # the site binding's URL; the owner confirmed on 2026-12-15 that it is reachable from Lux compute nodes
export OUTPUT_DIR=/path/to/results/e3-mlip-lux-phosphorene-run1

./examples/run_e3_mlip_lux.sh
```

See [`examples/`](../../examples/) for the run script and the driver.

## Running as an ai4s campaign

```bash
export PYTHONPATH=tools  # from the ai4science-studio repo root
python3 -m ai4s run campaigns/e3-mlip-lux/campaign.yaml \
  --set run_id="e3-mlip-lux-phosphorene-run1"
```

`MATSIM_AGENTS_REPO`, `MATSIM_SIF`, `MATSIM_MACE_OVERLAY`,
`MATSIM_MACE_CHECKPOINT`, and `IGNITE_TOKEN` are read from the
environment (not passed via `--set`) so the checkpoint/overlay paths and
the secret don't land in a committed campaign invocation.
