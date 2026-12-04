#!/usr/bin/env bash
# Build the matsim-agents pip-dependency overlay for AI4Science Studio's containerised stage mode
# (MATSIM_CONTAINER=1). See torch-container.md. Run on a LOGIN node (needs internet; compute nodes have none).
#
# Required env:
#   MATSIM_SIF            ROCm PyTorch SIF (the image's torch is used untouched)
#   MATSIM_AGENTS_REPO    engine checkout at the campaign pin (its pyproject.toml dependencies are installed)
# Optional env:
#   MATSIM_CONTAINER_OVERLAY   output ext3 image (default: <dir of SIF>/../overlays/matsim-overlay.img)
#   OVERLAY_SIZE_MB            default 3072
#   EXTRA_PIP                  extra requirements the engine imports but does not declare (default "click": matsim_agents.cli
#                              imports it directly; recent typer no longer pulls it in, engine pin b09096cf)
#   BUILD_TMP                  node-local build dir (default ${TMPDIR:-/tmp}/matsim-overlay-build-$USER-$$)
#   APPTAINER_CACHEDIR / APPTAINER_TMPDIR  put on project scratch, never NFS home
set -euo pipefail
: "${MATSIM_SIF:?set MATSIM_SIF}"
: "${MATSIM_AGENTS_REPO:?set MATSIM_AGENTS_REPO}"
[[ -f "${MATSIM_SIF}" ]] || { echo "SIF not found: ${MATSIM_SIF}" >&2; exit 1; }
[[ -f "${MATSIM_AGENTS_REPO}/pyproject.toml" ]] || { echo "no pyproject.toml in ${MATSIM_AGENTS_REPO}" >&2; exit 1; }
OVERLAY="${MATSIM_CONTAINER_OVERLAY:-$(dirname "$(dirname "${MATSIM_SIF}")")/overlays/matsim-overlay.img}"
SIZE_MB="${OVERLAY_SIZE_MB:-3072}"
EXTRA_PIP="${EXTRA_PIP-click}"
BUILD_TMP="${BUILD_TMP:-${TMPDIR:-/tmp}/matsim-overlay-build-${USER:-u}-$$}"
STAGE="${BUILD_TMP}/stage"; LOCAL_IMG="${BUILD_TMP}/matsim-overlay.img"
mkdir -p "${STAGE}" "$(dirname "${OVERLAY}")"
trap 'rm -rf "${BUILD_TMP}"' EXIT
echo "SIF=${MATSIM_SIF}  engine=${MATSIM_AGENTS_REPO}  overlay=${OVERLAY} (${SIZE_MB} MB)  build=${BUILD_TMP}"

# 1. Install the engine's declared dependencies into a staging dir. `pip --target` does not see the image's
#    torch, and the engine declares no torch dependency, so nothing torch-sized is downloaded. Default PyPI only
#    --ignore-installed keeps the target dir self-contained whatever the image's own venv holds.
#    (no --extra-index-url: the ROCm 7.14 indices drag in ~16 GB of _rocm_sdk_* packages; see rocm.md).
cat > "${BUILD_TMP}/install.sh" <<'INNER'
set -euo pipefail
[ -f /opt/venv/bin/activate ] && source /opt/venv/bin/activate
python3 - "$MATSIM_AGENTS_REPO/pyproject.toml" > "$BUILD_TMP/requirements.txt" <<'PY'
import sys, tomllib
print("\n".join(tomllib.load(open(sys.argv[1], "rb"))["project"]["dependencies"]))
PY
for r in $EXTRA_PIP; do echo "$r" >> "$BUILD_TMP/requirements.txt"; done
cat "$BUILD_TMP/requirements.txt"
pip install -q --no-cache-dir --ignore-installed --target "$STAGE" -r "$BUILD_TMP/requirements.txt" 2>&1 | tail -8
for p in torch torchvision torchaudio torchgen functorch nvidia triton _rocm_sdk_libraries _rocm_sdk_core cuda; do
  rm -rf "$STAGE/$p" "$STAGE/$p"-*.dist-info 2>/dev/null || true
done
rm -rf "$STAGE"/amd_torch_device* "$STAGE"/amd-torch-device* "$STAGE/bin" 2>/dev/null || true
INNER
APPTAINER_ARGS=(--bind "${BUILD_TMP}:${BUILD_TMP}" --bind "${MATSIM_AGENTS_REPO}:${MATSIM_AGENTS_REPO}:ro"
  --env "BUILD_TMP=${BUILD_TMP}" --env "STAGE=${STAGE}" --env "MATSIM_AGENTS_REPO=${MATSIM_AGENTS_REPO}" --env "EXTRA_PIP=${EXTRA_PIP}")
apptainer exec "${APPTAINER_ARGS[@]}" "${MATSIM_SIF}" bash "${BUILD_TMP}/install.sh"

# 2. Populate a node-local ext3 overlay (FUSE writes to NFS/Lustre are slow), then copy it into place.
apptainer overlay create --size "${SIZE_MB}" "${LOCAL_IMG}"
apptainer exec "${APPTAINER_ARGS[@]}" --overlay "${LOCAL_IMG}:rw" "${MATSIM_SIF}" \
  bash -c 'mkdir -p /opt/matsim-pkgs && cp -r "$STAGE"/. /opt/matsim-pkgs/ && du -sh /opt/matsim-pkgs'
cp "${LOCAL_IMG}" "${OVERLAY}"

# 3. Verify: the image's ROCm torch must be intact and the engine importable from the overlay.
apptainer exec --overlay "${OVERLAY}:ro" --bind "${MATSIM_AGENTS_REPO}:${MATSIM_AGENTS_REPO}:ro" \
  --env "PYTHONPATH=${MATSIM_AGENTS_REPO}/src:/opt/matsim-pkgs" "${MATSIM_SIF}" python3 -c \
  "import torch, pymatgen, ase; from matsim_agents.cli import app; assert torch.version.hip, torch.__version__; print('torch', torch.__version__, 'hip', torch.version.hip, '| ase', ase.__version__, '| engine CLI ok')"
echo "overlay ready: ${OVERLAY}"
