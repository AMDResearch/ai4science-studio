#!/usr/bin/env bash
# Extend the torch-container overlay (build-torch-overlay.sh) with HydraGNN so `matsim-agents properties run` on
# w_bcc_hydragnn.yaml can load the BEST6 checkpoint. Run on a LOGIN node (internet; no GPU or compute needed).
# Writes a NEW overlay image (the base overlay is copied, never modified). See torch-container.md.
#
# What goes into the new overlay (the image's ROCm torch is never touched):
#   /opt/hydragnn-src     git checkout of the HydraGNN commit pinned by the engine (benchmarks/e4_mlip/frozen-source.json);
#                         the engine refuses a logdir unless the imported hydragnn is a clean checkout at that commit
#   /opt/hydragnn-pkgs    pip --target packages of the engine's `hydragnn` extra (e3nn, torch-ema, torchmetrics,
#                         torch-geometric; torch/torchvision are the image's), HydraGNN's runtime deps, mpi4py, and a
#                         pure-PyTorch torch_scatter stand-in (torch_scatter_shim/; no ROCm wheel exists and the image has
#                         no rocm[devel] SDK, so the extension cannot be compiled)
#   /opt/hydragnn-mpich   MPICH from PyPI (libmpi) that mpi4py loads; HydraGNN imports mpi4py unconditionally
# Run with:  MATSIM_CONTAINER_PYPATH=/opt/matsim-pkgs:/opt/hydragnn-pkgs:/opt/hydragnn-src
#            MATSIM_CONTAINER_ENV=MPI4PY_LIBMPI=/opt/hydragnn-mpich/lib/libmpi.so.12
#
# Required env:  MATSIM_SIF, MATSIM_AGENTS_REPO (engine checkout; its pyproject extra and frozen-source.json are read),
#                MATSIM_CONTAINER_OVERLAY (the BASE overlay from build-torch-overlay.sh)
# Optional env:  MATSIM_HYDRAGNN_OVERLAY (output; default: <base overlay dir>/matsim-hydragnn-overlay.img)
#                HYDRAGNN_REPO / HYDRAGNN_COMMIT (default: from the engine's frozen-source.json)
#                OVERLAY_SIZE_MB (default 5120), BUILD_TMP (node-local), APPTAINER_CACHEDIR / APPTAINER_TMPDIR (project scratch)
set -euo pipefail
: "${MATSIM_SIF:?set MATSIM_SIF}"
: "${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO}"
: "${MATSIM_CONTAINER_OVERLAY:?set MATSIM_CONTAINER_OVERLAY (base overlay from build-torch-overlay.sh)}"
[[ -f "${MATSIM_SIF}" && -f "${MATSIM_CONTAINER_OVERLAY}" ]] || { echo "SIF or base overlay missing" >&2; exit 1; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${MATSIM_HYDRAGNN_OVERLAY:-$(dirname "${MATSIM_CONTAINER_OVERLAY}")/matsim-hydragnn-overlay.img}"
SIZE_MB="${OVERLAY_SIZE_MB:-5120}"
BUILD_TMP="${BUILD_TMP:-${TMPDIR:-/tmp}/matsim-hydragnn-build-${USER:-u}-$$}"
mkdir -p "${BUILD_TMP}"
PIN="${MATSIM_AGENTS_REPO}/benchmarks/e4_mlip/frozen-source.json"
# The login node's python3 may lack tomllib (< 3.11): run the small helpers in the image's python.
sifpy() { apptainer exec --bind "${MATSIM_AGENTS_REPO}:${MATSIM_AGENTS_REPO}:ro" ${BUILD_TMP:+--bind "${BUILD_TMP}:${BUILD_TMP}"} "${MATSIM_SIF}" python3 "$@"; }
HYDRAGNN_REPO="${HYDRAGNN_REPO:-$(sifpy -c "import json,sys;print(json.load(open(sys.argv[1]))['repository'])" "${PIN}")}"
HYDRAGNN_COMMIT="${HYDRAGNN_COMMIT:-$(sifpy -c "import json,sys;print(json.load(open(sys.argv[1]))['commit'])" "${PIN}")}"
[[ "${HYDRAGNN_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "bad HYDRAGNN_COMMIT '${HYDRAGNN_COMMIT}'" >&2; exit 1; }
LOCAL_IMG="${BUILD_TMP}/hydragnn-overlay.img"
mkdir -p "${BUILD_TMP}" "$(dirname "${OUT}")"
trap 'rm -rf "${BUILD_TMP}"' EXIT
echo "SIF=${MATSIM_SIF} base=${MATSIM_CONTAINER_OVERLAY} out=${OUT} HydraGNN=${HYDRAGNN_REPO}@${HYDRAGNN_COMMIT}"

# Engine `hydragnn` extra minus torch/torchvision (those are the image's). Constraints keep the engine's
# scientific ABI (ase/numpy/scipy) from drifting. 
sifpy - "${MATSIM_AGENTS_REPO}/pyproject.toml" "${BUILD_TMP}" <<'PY'
import re, sys, tomllib
p = tomllib.load(open(sys.argv[1], "rb"))["project"]
extra = [r for r in p["optional-dependencies"]["hydragnn"] if not re.match(r"(torch|torchvision)\s*[<>=]", r)]
cons = [r for r in p["dependencies"] if re.match(r"(ase|numpy|scipy)==", r)]
# HydraGNN's own runtime imports that the extra does not list.
extra += ["tensorboard", "psutil", "scikit-learn", "matplotlib", "tqdm", "pyyaml", "vesin", "h5py",
          "lightning-utilities", "opt_einsum", "opt_einsum_fx"]
open(sys.argv[2] + "/extra.txt", "w").write("\n".join(extra) + "\n")
open(sys.argv[2] + "/constraints.txt", "w").write("\n".join(cons) + "\n")
PY

cat > "${BUILD_TMP}/install.sh" <<'INNER'
set -euo pipefail
source /opt/venv/bin/activate
export MAX_JOBS=4
PK=/opt/hydragnn-pkgs; MP=/opt/hydragnn-mpich; SRC=/opt/hydragnn-src
mkdir -p "$PK" "$SRC"
echo "--- MPICH + mpi4py"
pip install -q --no-cache-dir --no-deps --prefix "$MP" mpich 2>&1 | grep -v notice || true
MPICC="$MP/bin/mpicc" pip install -q --no-cache-dir --no-deps --target "$PK" mpi4py 2>&1 | grep -v notice || true
echo "--- packages (e3nn, torch-ema, torchmetrics, opt_einsum_fx declare torch: --no-deps; constraints pin ase/numpy/scipy)"
grep -v -E '^(e3nn|torch-ema|torchmetrics|opt_einsum_fx)' "$BUILD_TMP/extra.txt" > "$BUILD_TMP/with_deps.txt"
grep -E '^(e3nn|torch-ema|torchmetrics|opt_einsum_fx)' "$BUILD_TMP/extra.txt" > "$BUILD_TMP/no_deps.txt"
pip install -q --no-cache-dir -c "$BUILD_TMP/constraints.txt" --target "$PK" -r "$BUILD_TMP/with_deps.txt" 2>&1 | grep -v notice | tail -5 || true
pip install -q --no-cache-dir --no-deps --target "$PK" -r "$BUILD_TMP/no_deps.txt" 2>&1 | grep -v notice | tail -5 || true
for p in torch torchvision torchaudio torchgen functorch nvidia triton _rocm_sdk_libraries _rocm_sdk_core cuda setuptools pkg_resources _distutils_hack; do
  rm -rf "$PK/$p" "$PK/$p"-*.dist-info 2>/dev/null || true
done
rm -rf "$PK"/amd_torch_device* "$PK/bin" "$PK"/distutils-precedence.pth 2>/dev/null || true
cp -r "$SHIM_DIR/torch_scatter" "$PK/torch_scatter"
echo "--- HydraGNN source @ $HYDRAGNN_COMMIT (fetch only that commit)"
cd "$SRC"; git init -q .; git remote add origin "$HYDRAGNN_REPO"
git fetch -q --depth 1 origin "$HYDRAGNN_COMMIT"; git checkout -q --detach FETCH_HEAD
[ "$(git rev-parse HEAD)" = "$HYDRAGNN_COMMIT" ] || { echo "checkout is not $HYDRAGNN_COMMIT" >&2; exit 1; }
du -sh "$PK" "$MP" "$SRC"
INNER

# Work on a node-local copy of the base overlay (FUSE writes to NFS/Lustre are slow), grown to SIZE_MB.
cp "${MATSIM_CONTAINER_OVERLAY}" "${LOCAL_IMG}"
truncate -s "${SIZE_MB}M" "${LOCAL_IMG}"
e2fsck -fy "${LOCAL_IMG}" >/dev/null 2>&1 || true
resize2fs "${LOCAL_IMG}" >/dev/null 2>&1 || { echo "resize2fs failed (need e2fsprogs); set OVERLAY_SIZE_MB to the base size or fix" >&2; exit 1; }
apptainer exec --overlay "${LOCAL_IMG}:rw" --bind "${BUILD_TMP}:${BUILD_TMP}" --bind "${SCRIPT_DIR}:${SCRIPT_DIR}:ro" \
  --env "BUILD_TMP=${BUILD_TMP}" --env "SHIM_DIR=${SCRIPT_DIR}/torch_scatter_shim" \
  --env "HYDRAGNN_REPO=${HYDRAGNN_REPO}" --env "HYDRAGNN_COMMIT=${HYDRAGNN_COMMIT}" "${MATSIM_SIF}" bash "${BUILD_TMP}/install.sh"
cp "${LOCAL_IMG}" "${OUT}"

# Verify: the image's ROCm torch intact, HydraGNN imports from the pinned clean checkout, shim matches PyG scatter.
apptainer exec --overlay "${OUT}:ro" --bind "${MATSIM_AGENTS_REPO}:${MATSIM_AGENTS_REPO}:ro" \
  --env "PYTHONPATH=${MATSIM_AGENTS_REPO}/src:/opt/matsim-pkgs:/opt/hydragnn-pkgs:/opt/hydragnn-src" \
  --env "MPI4PY_LIBMPI=/opt/hydragnn-mpich/lib/libmpi.so.12" "${MATSIM_SIF}" python3 -c "
import torch, subprocess, hydragnn, torch_scatter, torch_geometric, e3nn
from mpi4py import MPI
from torch_geometric.utils import scatter as g
assert torch.version.hip, torch.__version__
x = torch.randn(10, 3); i = torch.randint(0, 4, (10,))
assert all(torch.allclose(torch_scatter.scatter(x, i, 0, dim_size=5, reduce=r), g(x, i, 0, dim_size=5, reduce=r), atol=1e-6) for r in ('sum', 'mean', 'max', 'min'))
from matsim_agents.backends.mlip.hydragnn_source import imported_hydragnn_root
root = imported_hydragnn_root()
head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
dirty = subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
assert head == '${HYDRAGNN_COMMIT}' and not dirty, (head, dirty)
print('torch', torch.__version__, '| PyG', torch_geometric.__version__, '| e3nn', e3nn.__version__, '| hydragnn @', head[:8], root, '| mpi', MPI.Get_library_version().splitlines()[0])
"
echo "hydragnn overlay ready: ${OUT}"
