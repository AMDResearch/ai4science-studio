# Running W-alloy stages with torch: container mode

The login-node venv (`MATSIM_PY`) built from the engine has no torch, so stages that import it fail (for example
`matsim-agents properties run`, HydraGNN/MACE MLIP stages, active learning with an MLIP). Stage scripts can instead run
python inside the ROCm PyTorch image, the same pattern as the E3 recipe (`run_e3_mlip_lux.sh`): base SIF plus a read-only
overlay holding the extra pip packages, bound repo and output directories, `PYTHONPATH` set to the engine `src` and the overlay packages.

```bash
export MATSIM_CONTAINER=1
export MATSIM_SIF=/path/to/pytorch_rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.12.0.sif   # sites/lux.yaml containers.sif
export MATSIM_CONTAINER_OVERLAY=/path/to/matsim-overlay.img   # optional ext3 overlay, mounted :ro
export MATSIM_CONTAINER_PYPATH=/opt/matsim-pkgs               # default; where the overlay holds the pip --target packages
export MATSIM_CONTAINER_ROCM=1                                # only on GPU nodes (adds --rocm); omit on the login node
tools/hpc/campaign_launch.sh campaigns/w-alloy-lux/campaign.yaml --stage higher_level_dry_runs --submit
```

`campaigns/w-alloy-lux/stages/_common.sh` then writes a small wrapper that becomes `MATSIM_PY`
(`apptainer exec [--rocm] [--overlay ...] --bind <engine> --bind <output> --bind <pseudo> --env PYTHONPATH=... SIF python3 "$@"`),
so every stage script works unchanged. `MATSIM_PY` is ignored in this mode. Without `MATSIM_CONTAINER=1` nothing changes.

Building the overlay (not done yet; do on a login node, node-local or project scratch, never the 20 GB pull into NFS home):
create an ext3 image, then inside the SIF `pip install --target /opt/matsim-pkgs --no-deps` the engine's requirements that the image
lacks (ase 3.29.0, pymatgen >= 2026.10.24, pydantic, pyyaml, typer/rich as in `pyproject.toml`), keeping the image's torch untouched
(see each model's `build_overlay_amd.sh`). Which W-alloy stages need torch: only `properties run` (HydraGNN) and `active_learning`
(MLIP MD and the fine-tuner). `validate`, `plan`, input generation, magnetic/NEB prepare and `resources` do not.
