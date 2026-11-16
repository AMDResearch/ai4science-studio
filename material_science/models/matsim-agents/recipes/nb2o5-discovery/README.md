# Nb2O5 three-round discovery smoke test

Reproduces a colleague-documented procedure for comparing LLMs as the
hypothesis-proposing agent in a `matsim-agents` discovery loop, run for this
lab's environment (OLCF-Lux, Ignite-hosted LLMs). DFT and active-learning
handoff are disabled — this is an MLIP-only smoke test.

## Algorithm

Per round (3 rounds total), for the fixed composition `Nb2O5`:

1. The LLM is shown the cumulative ranking and excluded/unconverged results
   from prior rounds and revises its hypothesis about which phase(s) are
   likely stable.
2. Seed generation requests up to **one AFLOW-prototype decoration** and
   **one pyXtal random structure** for the composition.
3. Each candidate's SOAP descriptor is compared against every previously
   *retained* structure; a candidate is retained only if its novelty score
   exceeds 0.05x the round's own median nearest-neighbour novelty (upstream's relative rule from `benchmarks/e3/run.py`), otherwise it is dropped before relaxation.
4. Retained candidates get a **fixed-cell** MACE/FIRE relaxation
   (`maxiter=60`, `maxstep=0.10 Å`, `fmax=0.05 eV/Å`).
5. Converged relaxations are ranked by energy per atom; the ranking plus the
   list of excluded/unconverged candidates is sent back to the LLM for round
   `n+1`.

## Deviations from the original spec

- **LLM backend:** the original procedure assumed GitHub Copilot. This lab's
  hard constraint is that all LLM inference must go through the existing
  Ignite-hosted vLLM proxy — never a new self-hosted model. The recipe talks
  to that proxy via an OpenAI-compatible client instead.
- **`LLM_MAX_TOKENS`:** raised from the originally documented 512 to 4096.
  Copilot never enforced the cap; the Ignite proxy does, and 512 reliably
  truncates replies from le-chonk/muse-spark (reasoning models that spend
  budget on `<think>` before the answer).
- **Known upstream limitation (verified, not just inferred):** pyXtal does
  not honor the requested RNG seed in this framework version — identical
  requested seeds produce genuinely different generated structures
  (different lattice vectors, different atom/Wyckoff counts) across separate
  process runs. The AFLOW-prototype path, by contrast, is bit-identical
  across runs. This means run-to-run convergence outcomes are governed by
  pyXtal's RNG, not by which LLM drives the hypothesis loop — treat
  per-model convergence-rate comparisons as observational, not conclusive,
  especially at small run counts.

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `MATSIM_AGENTS_REPO` | Yes | Path to the cloned `ORNL/matsim-agents` checkout. |
| `MATSIM_VENV` | Yes | Python venv with matsim-agents' deps installed. |
| `MATSIM_VLLM_BASE_URL` | Yes | Ignite vLLM proxy base URL for the target model, e.g. `http://127.0.0.1:18180/v1`. |
| `MATSIM_LLM_MODEL` | Yes | Ignite-hosted model id (`le-chonk` or `muse-spark`). |
| `MATSIM_VLLM_API_KEY` | Yes | Bearer key for the proxy. Never commit; export from a gitignored key file. |
| `OUTPUT_DIR` | No | Run output directory; must not already exist. Defaults under `AI4S_OUTPUT_DIR` inside a campaign. |

## Quick start (standalone)

```bash
export MATSIM_AGENTS_REPO=/path/to/matsim-agents
export MATSIM_VENV=/path/to/venv-with-matsim-agents-deps
export MATSIM_VLLM_API_KEY="$(cat /path/to/ignite_key)"
export MATSIM_LLM_MODEL=le-chonk
export MATSIM_VLLM_BASE_URL=http://127.0.0.1:18180/v1
export OUTPUT_DIR=/path/to/results/nb2o5-le-chonk-run1

./examples/run_nb2o5_discovery.sh
```

See [`examples/`](../../examples/) for the run script, preflight check, and
the vendored discovery driver.

## Running as a 5-runs-per-model campaign

Use the repo's `ai4s` campaign runner (`campaigns/nb2o5-discovery/`) to run
this recipe under the standard stage/result contract. Each invocation is one
run; sweep over `(model, run index)` externally, e.g.:

```bash
export PYTHONPATH=tools  # from the ai4science-studio repo root
for model_port in le-chonk:18180 muse-spark:18181; do
  model="${model_port%%:*}"; port="${model_port##*:}"
  for i in 1 2 3 4 5; do
    python3 -m ai4s run campaigns/nb2o5-discovery/campaign.yaml \
      --set MATSIM_LLM_MODEL="$model" \
      --set MATSIM_VLLM_BASE_URL="http://127.0.0.1:${port}/v1" \
      --set run_id="nb2o5-${model}-run${i}"
  done
done
```

`MATSIM_AGENTS_REPO`, `MATSIM_VENV`, and `MATSIM_VLLM_API_KEY` are read from
the environment (not passed via `--set`) so the secret never lands in a
shell history or a committed script.
