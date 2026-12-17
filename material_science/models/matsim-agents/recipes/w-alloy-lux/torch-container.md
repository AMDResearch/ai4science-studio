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
`/sys/class/kfd` warnings). On GPU nodes set it.

Which W-alloy stages need torch: `properties run` (HydraGNN) and `active_learning` (MLIP MD and the fine-tuner). `validate`, `plan`,
`properties plan`, input generation, magnetic/NEB prepare and `resources` do not. The base overlay carries only the engine
dependencies; `properties run` also needs the HydraGNN package, its dependencies and a checkpoint (next section). Without them
it starts in the container and every model evaluation fails (`strain -0.030: model evaluation failed`).

## HydraGNN overlay (validated on a Lux MI355X, 2026-12-04, engine fork branch d2fa5a81 = pin b09096cf + click dependency)

`build-hydragnn-overlay.sh` copies the base overlay and adds, on a LOGIN node (about 1 minute, no GPU needed; final image 5 GB, ~0.55 GB added):

| Path in overlay | Contents |
| --- | --- |
| `/opt/hydragnn-src` | `https://github.com/allaffa/HydraGNN.git` at the commit pinned by the engine (`benchmarks/e4_mlip/frozen-source.json`, 81d5b883), fetched as one commit with `.git`; the engine refuses a logdir unless the imported `hydragnn` is a clean checkout at that commit |
| `/opt/hydragnn-pkgs` | the engine's `hydragnn` extra without torch/torchvision (torch-geometric 2.8.0, e3nn 0.5.1, torch-ema 0.3, torchmetrics 1.4.0), HydraGNN's runtime imports (tensorboard, scikit-learn, vesin, h5py, ...), mpi4py 4.1, and a pure-PyTorch `torch_scatter` stand-in |
| `/opt/hydragnn-mpich` | MPICH 5.0.2 from PyPI (libmpi) loaded by mpi4py |

```bash
export MATSIM_SIF=...  MATSIM_AGENTS_REPO=...  MATSIM_CONTAINER_OVERLAY=<base overlay>           # as above
export MATSIM_HYDRAGNN_OVERLAY=$AI4S_IMAGE_CACHE/overlays/matsim-hydragnn-overlay.img           # output
material_science/models/matsim-agents/recipes/w-alloy-lux/build-hydragnn-overlay.sh

# run on a GPU node (account on the sbatch command line only)
export MATSIM_CONTAINER=1 MATSIM_CONTAINER_ROCM=1 MATSIM_CONTAINER_OVERLAY=$MATSIM_HYDRAGNN_OVERLAY
export MATSIM_CONTAINER_PYPATH=/opt/matsim-pkgs:/opt/hydragnn-pkgs:/opt/hydragnn-src
export MATSIM_CONTAINER_ENV=MPI4PY_LIBMPI=/opt/hydragnn-mpich/lib/libmpi.so.12   # comma-separated KEY=VAL, passed with --env
export MATSIM_HYDRAGNN_LOGDIR=<BEST6 logdir>  MATSIM_HYDRAGNN_CHECKPOINT=multidataset_hpo-BEST6-fp64_epoch_97.pk
```

Things that are not obvious (each cost a failed attempt):
- **No compiled PyG extensions.** `torch-scatter` has no ROCm wheel, and the rocm/pytorch 7.14.1 image has no `rocm[devel]` SDK (`hipcc`
  fails: `rocm_sdk_devel module ... is not installed`, `clang++` missing), so torch-scatter/-sparse/-cluster cannot be built on a login or
  compute node without first installing a multi-GB SDK. HydraGNN at the pinned commit imports `torch_scatter` at module level but only
  calls `scatter` and `scatter_add`; `torch_scatter_shim/` implements those with `Tensor.scatter_add_`/`scatter_reduce_` (checked equal to
  `torch_geometric.utils.scatter` for sum/mean/min/max, runs on the GPU). `scatter_max`/`scatter_min` raise (no argmax). The Looong01
  pyg-rocm wheels that the HydraGNN model recipe uses are for torch 2.10/ROCm 7.1 and were not tried against torch 2.12/ROCm 7.14. The
  engine's calculator builds its periodic neighbour lists with HydraGNN's `RadiusGraphPBC` (vesin), so `torch_cluster` is not needed on this path;
  `torch_geometric.nn.radius_graph` (used by some HydraGNN example scripts) raises `requires 'pyg-lib>=0.6.0'`.
- **mpi4py needs a libmpi.** HydraGNN imports `mpi4py` unconditionally, the image has no MPI, and mpi4py 4.1 loads libmpi at runtime
  (`RuntimeError: cannot load MPI library`) unless `MPI4PY_LIBMPI` names it, hence `MATSIM_CONTAINER_ENV`. mpi4py 4.0.x does not build with the image's setuptools.
  Do not bind the host `/opt/rocm*` or put the host `LD_LIBRARY_PATH` in front: the Lux host modules point at ROCm 7.2.4.
- **PyPI `mpich` installs its libraries only with `--prefix`**; with `--target` only `bin/` and `include/` land.
- **`opt_einsum_fx` (and e3nn, torch-ema, torchmetrics) depend on torch**: installing them with dependencies pulled the CUDA torch stack
  (~5 GB, "No space left on device"). They are installed `--no-deps`; the builder strips torch/nvidia/triton anyway.
- **The base overlay is copied, not modified**, so the other overlay keeps working; the new image is a superset of it.

### Checkpoint (not obtained)

`w_bcc_hydragnn.yaml` expects the BEST6 logdir (`multidataset_hpo-BEST6-fp64/` with `config.json` and `multidataset_hpo-BEST6-fp64_epoch_97.pk`,
sha256 8532b032...; `energy-convention.json` and related files are read from the same logdir). It is not on Hugging Face (the
`mlupopa/HydraGNN_Predictive_GFM_2024` model is the 2024 GFM ensemble, a different architecture without the OMat24 branch) and the engine's
docs only say it is uploaded separately (see the engine's `docs/hydragnn-frozen-source.md`). Obtain it from the ORNL authors/the machine where it
was uploaded (Frontier/Aurora trees mentioned there) and place it on project scratch; do not put it on NFS home.

### GPU-node check (`smoke_hydragnn_overlay.py` run under `apptainer exec --rocm` with the overlay and the env above)

One 1-GPU `batch` job (MI355X, gfx950): `torch 2.12.0+rocm7.14.1`, `cuda.is_available() True`, matmul on the GPU, `import hydragnn` from the
pinned clean checkout, MPI init, shim `scatter` on the GPU, and a random-weight PAINN forward on a 54-atom bcc W cell (vesin PBC neighbour
list, 26 neighbours per atom inside 5 A) all worked; peak GPU memory 268 MB, 30 s. This is a plumbing check only (random weights),
not a physics result. `properties run` of a trimmed W bcc config (2x2x2, 5 strains, other stages off) through the `MATSIM_CONTAINER` +
`MATSIM_CONTAINER_ROCM` stage path then starts and fails in 8 s at the missing checkpoint: the engine reports only `model evaluation
failed`, and calling `matsim_agents.backends.mlip.calculator.build_hydragnn_calculator` on the same logdir shows the real error,
`FileNotFoundError: HydraGNN config.json not found in <logdir>` (no longer an ImportError). The first check on a real BEST6 logdir is the
next step; torch-scatter shim numerics, `verify_hydragnn_source` and the strict checkpoint load are exercised only then.
