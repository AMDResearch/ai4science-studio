# matsim-agents

**Hugging Face:** N/A — this is a multi-agent orchestration framework, not a hosted checkpoint. See "Obtaining model weights" below.
**Upstream code:** [`ORNL/matsim-agents`](https://github.com/ORNL/matsim-agents) (branch `research/numerical-results-refresh`)
**License:** [BSD 3-Clause](https://github.com/ORNL/matsim-agents/blob/main/LICENSE)
**Task:** LLM-guided multi-agent crystal structure discovery — seed generation (AFLOW prototypes, pyXtal), SOAP novelty filtering, MACE/ASE relaxation, and stability ranking, with an LLM proposing/revising the search hypothesis each round.

## What it does

`matsim-agents` orchestrates an LLM, a machine-learned interatomic potential
(MLIP), and ASE-based atomistic workflows into one agentic loop: the LLM
proposes a hypothesis, the framework generates candidate crystal structures
for a target composition, filters out structures too similar to ones already
retained (SOAP descriptors), relaxes retained candidates with the MLIP, ranks
converged relaxations by energy per atom, and reports the cumulative ranking
back to the LLM so it can revise its hypothesis for the next round.

This repo currently wires up one recipe from that framework —
[`recipes/nb2o5-discovery/`](recipes/nb2o5-discovery/) — reproducing a
documented three-round Nb2O5 discovery smoke test. The upstream framework
supports other MLIP backends (HydraGNN, UMA) and a broader CLI
(`supervisor-run`, active-learning handoff to DFT); only the discovery path
exercised by this recipe is covered here.

## Obtaining model weights

There is no model checkpoint to download for `matsim-agents` itself:

- **LLM:** this recipe never hosts or downloads an LLM. It calls out to
  whatever OpenAI-compatible endpoint you point `MATSIM_VLLM_BASE_URL` at —
  on this lab's cluster, that is an existing per-user Ignite-hosted vLLM
  proxy running on the login node (hard site constraint: no self-hosted
  LLM/SLURM jobs for this tool).
- **MLIP:** the recipe uses the MACE-OMAT-0 medium foundation model
  (`mace.calculators.mace_mp(model="medium-omat-0")`), which auto-downloads
  from its GitHub release on first use and caches to `~/.cache/mace/`.

## Why there is no container for this recipe

`examples/docker_run.sh` is a stub, not a launcher. This recipe only needs a
CPU Python environment (MACE/FIRE relaxation is CPU-only here) and an
existing LLM endpoint reachable over HTTP — there is nothing GPU- or
container-specific to provision. See the stub for the venv setup it points
to instead.

## Recipes

| Recipe | Summary |
|---|---|
| [`recipes/nb2o5-discovery/`](recipes/nb2o5-discovery/) | Three-round LLM-guided Nb2O5 discovery smoke test |
| [`recipes/e3-mlip-lux/`](recipes/e3-mlip-lux/) | Lux-native E3-MLIP phosphorene exploration (MLIP only) |
| [`recipes/e3-qe-lux/`](recipes/e3-qe-lux/) | E3-QE/MACE six-material AL protocol on Lux (in progress). Agent takeover: [`TAKEOVER.md`](recipes/e3-qe-lux/TAKEOVER.md), [`KNOWLEDGE-BASE.md`](recipes/e3-qe-lux/KNOWLEDGE-BASE.md); slash command `/run-matsim-e3-qe-lux`; status: `STATUS-e3-lux-for-max.md` |
| [`recipes/w-alloy-lux/`](recipes/w-alloy-lux/) | W-alloy 1,024-atom BCC DFT campaign on Lux (WIP scaffold, nothing run; keynote showcase). Declared with a pinned engine and site overlay: [`docs/campaign-layering.md`](../../../docs/campaign-layering.md) |

## Acknowledgements and citation

- **Upstream repo:** [ORNL/matsim-agents](https://github.com/ORNL/matsim-agents)
- **Maintained by:** Oak Ridge National Laboratory, Multi-Agentic AI for Materials
