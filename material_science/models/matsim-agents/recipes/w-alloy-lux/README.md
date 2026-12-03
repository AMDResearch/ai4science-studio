# W-alloy campaign on Lux (WIP, keynote showcase)

**Status: scaffold only. Nothing has been run.** Research and engineering use only.

Declared in Studio as `campaigns/w-alloy-lux/campaign.yaml` (engine pinned to upstream main
`501f117`, site overlay `sites/lux.yaml`, DFT stages gated off by `resources.dft.enabled: false`).
See `docs/campaign-layering.md`. Dry run: `tools/hpc/campaign_launch.sh campaigns/w-alloy-lux/campaign.yaml`.
Stage scripts are still declared TODOs; Lux launchers will live in Studio, not in the engine fork.

Upstream reference: ORNL/matsim-agents PR #83 (already merged to upstream main),
`docs/workflows/w-alloy-first-test.md` at the pinned commit ("First end-to-end test of the W-alloy
campaign on Frontier"). Target: a 100K-agent demonstration on Lux. The guide
covers a 1,024-atom BCC W640Ta128Cr64V96Hf32Mo64 DFT campaign; **the 100K-agent
orchestration is not described in it** and is still to be specified.

## What the upstream guide does (stages)

0. Scope: software-verified only; the campaign moved to W640Ta128Cr64V96Hf32Mo64 with provisional, unconverged 100/1200 Ry cutoffs and k 3x3x3 (the former 51/650 Ry and 2x2x2 are diagnostic-only and no longer current).
1. Setup (`PYTHONPATH=$PWD/src`, `XALT_EXECUTABLE_TRACKING=no`, `MATSIM_PSEUDO_DIR`).
2. Offline checks: `matsim-agents validate|plan examples/fusion_bcc_1024/application.yaml`, pytest subset.
3. Generate 1,024-atom QE inputs (`FullSupercellCampaign.prepare_campaign`, nothing submitted).
4. First real DFT: 128-atom 4x4x4 k-point convergence test (`scripts/qe_kpoint_convergence.py`, debug QoS).
5. Full 1,024-atom SCF (needs approval + non-debug QoS).
6. Defect migration (NEB), 7. Radiation inputs (SPECTRA-PKA, OpenMC), 8. higher-level stages (dry runs by default), 9. result checks.

Rules to keep: no `#SBATCH -A` or absolute `-o/-e`/`/lustre/orion/` literals in `deployments/` scripts; do not commit `*.err` or run outputs; no submission larger than the 128-atom test without approval; a Slurm `COMPLETED` is not a QE success (check `pw.out` for both "convergence has been achieved" and "JOB DONE").

## Frontier -> Lux adaptations (to do)

| Frontier guide | Lux needs |
|---|---|
| Account `LRN110`, pseudo cache `/lustre/orion/lrn110/...` | Lux project (`ven136`) paths; stage pslibrary PBE PAW under the Lux project space and set `MATSIM_PSEUDO_DIR` |
| `deployments/frontier/...` sbatch/launchers, `build-qe-gpu-frontier.sh` | Lux equivalents: use the Lux-tuned GPU pw.x module (`qe/develop_omp5_76omp-lux-tuned`), 8 GPUs/node (Frontier: 8 GCDs) |
| `debug` QoS (2 h, 1 job/user) | Lux partition/QoS names (check `sinfo`/`sacctmgr`); size from measured timings |
| `.venv` from `install.sh` | Apptainer ROCm SIF + overlay (see e3-qe-lux lessons) |
| Success check | Parse `pw.out`, never rely on the exit code (Lux Open MPI debug build exits 134 after JOB DONE) |
| LLM stages | Ignite vLLM proxy `http://login1:18181/v1` works from compute nodes by login1 hostname (not 127.0.0.1) |

## Lessons carried over from the E3-QE Lux campaign

See `../e3-qe-lux/README.md`, `.cursor/skills/ai4science-studio/reference/rocm.md` and `STATUS-e3-lux-for-max.md`. Key ones:
- Success = `JOB DONE.` + converged energy/forces in the whole `pw.out`; return code is unreliable (exit 134).
- GPU pw.x has an SCF accuracy floor on large magnetic/+U cells (loose `conv_thr` is pilot-only; qualify against tighter references). BCC 128-atom cells needed beta 0.1 / ndim 12.
- Converge cutoff and k-points before claiming results: SSSP cutoffs moved Cantor/LiFePO4 forces 0.08-0.13 eV/A; fixed meshes can be badly unconverged on small cells. Use density-based k-meshes (constant reciprocal spacing) when cells change size.
- Size resource pools from measured timings; validate placement (`max_concurrent` <= job groups; mlip pool on the driver's node) with a real driver start before queueing big jobs.
- Never mix PBE and PBE+U labels; record method signature (incl. Hubbard U/projector).
- Use git worktrees for concurrent agents; check `git status --short` before commits; never print secrets.

## Decisions (user, 2026-11-25)

- **100K agents is the north-star goal, not a current requirement.** For now the focus is correctness and capability of the campaign.
- **Accounts:** use `ven136` and `csc709` as appropriate (account always on the sbatch command line, never `#SBATCH -A`).
- **Nodes:** start with a minimal set of nodes; scale only after each stage is verified.
- **Scope:** all stages are in scope (inputs, 128-atom DFT test, full 1,024-atom SCF, defects/NEB, radiation inputs, higher-level stages).
- **PR #83:** already merged to upstream main; the Studio campaign pins `ORNL/matsim-agents` at `501f117` (no `w-alloy-campaing` branch needed).
- **Split (2026-12-03):** Studio owns the campaign declaration and Lux specifics (launchers, accounts, LLM bindings, pool sizes); the engine owns the science. **DFT is off** until the non-DFT stages are validated.

## Open questions

1. Which account (ven136 or csc709) has allocation and QoS for each stage? Check `sacctmgr`/`sinfo` before submitting.
2. Node budget for the full 1,024-atom SCF (needs explicit approval per the upstream rules).

Do not run anything from this recipe until the E3-QE Lux pilot is finished; preparation (scripts, docs) is fine.

## Dependencies and current blockers

- Branch chain: this PR builds on `feature/e3-qe-lux-handoff` (E3-QE Lux takeover). Read
  `../e3-qe-lux/TAKEOVER.md` and `../e3-qe-lux/KNOWLEDGE-BASE.md` first.
- Multi-rank `pw.x` on Lux has been extremely slow since about 2026-11-20 (single rank works), which blocks the
  128-atom and 1,024-atom stages until it is resolved; see `../e3-qe-lux/KNOWLEDGE-BASE.md` section 2.
- Slurm account (`ven136` or `csc709`) is a per-job parameter passed on the sbatch command line.
