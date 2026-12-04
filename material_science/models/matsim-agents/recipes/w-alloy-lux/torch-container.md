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

## Pull, build and verify (validated on OLCF Lux, 2026-12-04, engine pin b09096cf)

Pick a project scratch directory (never NFS home: quota) and keep all paths in env vars; nothing below hardcodes an account.
Do the pull and the build on a LOGIN node (compute nodes have no internet). The pull is ~19.7 GB compressed
(`docker://rocm/pytorch:rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.12.0`) and takes about 40 minutes; the resulting SIF is 19.6 GB.
Use the fallback `rocm7.2.2_ubuntu24.04_py3.12_pytorch_release_2.10.0` only if the preferred pull fails.

```bash
export AI4S_IMAGE_CACHE=/lustre/orion/<project>/scratch/$USER/ai4s-images        # any project/scratch path
export APPTAINER_CACHEDIR=$AI4S_IMAGE_CACHE/../apptainer-cache APPTAINER_TMPDIR=$AI4S_IMAGE_CACHE/../apptainer-tmp
mkdir -p "$AI4S_IMAGE_CACHE" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
export MATSIM_SIF=$AI4S_IMAGE_CACHE/pytorch_rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.12.0.sif
# the proxy sometimes resets the first manifest request: retry
apptainer pull "$MATSIM_SIF" docker://rocm/pytorch:rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.12.0

# overlay with the engine's declared dependencies (pymatgen, ase 3.29.0, numpy 2.4.6, langgraph, ...) under /opt/matsim-pkgs
export MATSIM_AGENTS_REPO=/path/to/matsim-agents-at-the-pin
export MATSIM_CONTAINER_OVERLAY=$AI4S_IMAGE_CACHE/overlays/matsim-overlay.img
material_science/models/matsim-agents/recipes/w-alloy-lux/build-torch-overlay.sh   # ~1.1 GB content, 3 GB image, a few minutes

# verify (login node, CPU only, no Slurm)
apptainer exec "$MATSIM_SIF" python3 -c "import torch; print(torch.__version__, torch.version.hip)"   # 2.12.0+rocm7.14.1 7.14.x
export MATSIM_CONTAINER=1 OUTPUT_DIR=/tmp/torch-container-verify-$USER
ACCOUNT=<acct> tools/hpc/campaign_launch.sh campaigns/w-alloy-lux/campaign.yaml --stage offline_checks --submit   # login mode: runs, submits nothing
```

`build-torch-overlay.sh` installs `pyproject.toml` `dependencies` with `pip install --target ... --ignore-installed` from the default PyPI index only, strips every torch/CUDA/`_rocm_sdk_*` package, populates a node-local ext3 image and copies it into
place, then asserts `import torch` still reports the image's ROCm build and `matsim_agents.cli` imports. Lessons baked in
(`.cursor/skills/ai4science-studio/reference/rocm.md`): never use the ROCm 7.14 `--extra-index-url`, build on node-local disk, protect torch.
`EXTRA_PIP` (default `click`) adds packages the engine imports but does not declare: at pin b09096cf `matsim_agents/cli/_app.py` imports
`click` directly while recent `typer` no longer pulls it in, so `matsim-agents` failed with `No module named 'click'` until it was added.
`--ignore-installed` keeps the overlay self-contained regardless of what the image's venv holds (it was not the cause of the click failure).

Do not set `MATSIM_CONTAINER_ROCM=1` on the login node (no GPU: `torch.cuda.is_available()` is False and the ROCm agent logs harmless
`/sys/class/kfd` warnings). On GPU nodes set it; a GPU check on a compute node has not been done for this image and overlay.

Which W-alloy stages need torch: `properties run` (HydraGNN) and `active_learning` (MLIP MD and the fine-tuner). `validate`, `plan`,
`properties plan`, input generation, magnetic/NEB prepare and `resources` do not. Note that the overlay carries only the engine dependencies:
`properties run` also needs the HydraGNN package (and its PyG extensions) plus a checkpoint, see the HydraGNN overlay builder; without them
it starts in the container and every model evaluation fails (`strain -0.030: model evaluation failed`).
