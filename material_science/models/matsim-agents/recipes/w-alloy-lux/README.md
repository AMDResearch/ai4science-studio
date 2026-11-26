# W-alloy campaign on Lux (WIP, keynote showcase)

**Status: scaffold only. Nothing has been run.** Research and engineering use only.

Upstream reference: ORNL/matsim-agents PR #83 (`w-alloy-campaing` branch),
`docs/workflows/w-alloy-first-test.md` ("First end-to-end test of the W-alloy
campaign on Frontier"). Target: a 100K-agent demonstration on Lux. The guide
covers a 1,024-atom W-Ta-Cr-V-type BCC DFT campaign; **the 100K-agent
orchestration is not described in it** and is still to be specified.

## What the upstream guide does (stages)

0. Scope: software-verified only; cutoffs 51/650 Ry and k 2x2x2 are unconverged; `pristine_ferromagnetic` is `INPUT_BLOCKED`.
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

## Open questions (need the user / upstream owners)

1. What is a "100K agent" for this campaign (parallel LLM agents, DFT tasks, MLIP relaxations)? The upstream guide does not say.
2. Lux allocation, QoS and node budget for the first test and for the keynote demo.
3. Which stages are in scope for the keynote (DFT only, or NEB, radiation chain, active learning)?
4. Whether PR #83 is merged before we branch matsim-agents for Lux changes.

Do not run anything from this recipe until the E3-QE Lux pilot is finished and the above are settled.
