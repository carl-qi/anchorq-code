#!/usr/bin/env bash
# Build the RoboTwin runtime image (see robotwin/README.md).
#
# Usage: robotwin/runtime/build.sh [DOCKER BUILD OPTIONS ...]
#
#   ROBOTWIN_BENCHMARK_IMAGE  tag of the image (default: anchorq-robotwin:latest)
#
# The build context is robotwin/; the repository's anchorq/ package is passed
# as the named build context "anchorq". Options are passed on to docker build,
# e.g. --progress plain, --no-cache or --build-arg TORCH_CUDA_ARCH_LIST="8.0;9.0".
# Needs Docker with BuildKit and buildx (Docker Engine 23 or newer) and network
# access: it downloads about 12 GB and compiles PyTorch3D and CuRobo. The image
# is about 21 GB.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARK_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPOSITORY_ROOT="$(cd -- "${BENCHMARK_ROOT}/.." && pwd)"
IMAGE="${ROBOTWIN_BENCHMARK_IMAGE:-anchorq-robotwin:latest}"

if [[ ! -f "${REPOSITORY_ROOT}/anchorq/__init__.py" ]]; then
  echo "build.sh: ${REPOSITORY_ROOT}/anchorq/ not found; run this script from a full checkout of the repository" >&2
  exit 1
fi

docker build \
  --build-context "anchorq=${REPOSITORY_ROOT}/anchorq" \
  --file "${SCRIPT_DIR}/Dockerfile" \
  --tag "${IMAGE}" \
  "$@" \
  "${BENCHMARK_ROOT}"
