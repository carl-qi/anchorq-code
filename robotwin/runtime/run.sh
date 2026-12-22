#!/usr/bin/env bash
# Run one robotwin-benchmark command in the runtime image, on one GPU.
#
# Usage: robotwin/runtime/run.sh GPU_INDEX COMMAND [ARGS ...]
#   e.g. robotwin/runtime/run.sh 0 policy-smoke
#        robotwin/runtime/run.sh 0 train-frs-candidate-q --help
#
# The container sees only host GPU GPU_INDEX (the index nvidia-smi shows), runs
# as the calling user with --init and --ipc=host, is removed when it exits, and
# publishes no ports. Mounts:
#   /artifacts           $ROBOTWIN_ARTIFACTS (default robotwin/artifacts), outputs
#   /cache/huggingface   $ROBOTWIN_HF_CACHE (default ~/.cache/huggingface): the
#                        pi0.5 checkpoint and DINOv2, downloaded on first use
#   /cache/compiler      $ROBOTWIN_COMPILER_CACHE (default
#                        ~/.cache/anchorq-robotwin/compiler)/<image id>
#   /checkpoint          $ROBOTWIN_CHECKPOINT, read-only, if set: a local copy of
#                        the pi0.5 checkpoint; pass --checkpoint /checkpoint
#
# Optional environment:
#   ROBOTWIN_BENCHMARK_IMAGE  image (default anchorq-robotwin:latest)
#   ROBOTWIN_CONTAINER_NAME   container name
#   ROBOTWIN_CPUS, ROBOTWIN_MEMORY  docker run --cpus / --memory limits,
#                        e.g. 20 and 180g
#   ROBOTWIN_ENTRYPOINT  program to run instead of robotwin-benchmark, e.g. python
#   ROBOTWIN_MOUNT_SOURCE=1  mount this checkout's robotwin_benchmark, configs,
#                        runtime, pyproject.toml and anchorq read-only over the
#                        image's copies (use edited code without a rebuild)
#   HF_TOKEN, HF_ENDPOINT, HF_HUB_OFFLINE  passed through when set
#   PYTORCH_CUDA_ALLOC_CONF  passed through when set, e.g. expandable_segments:True
#                        on a GPU with little memory to spare
#   ROBOTWIN_WANDB_ENABLED=1  log to Weights & Biases. Only then are W&B
#                        variables passed into the container: WANDB_API_KEY,
#                        WANDB_BASE_URL, WANDB_ENTITY, WANDB_PROJECT, WANDB_MODE
#                        and ROBOTWIN_WANDB_{PROJECT,ENTITY,GROUP,RUN_NAME,RUN_ID,
#                        INIT_ATTEMPTS,INIT_RETRY_SECONDS}. W&B writes its local
#                        files to /artifacts/wandb.
set -euo pipefail

usage() {
  echo "usage: $0 GPU_INDEX COMMAND [ARGS ...]   (see the comments at the top of $0)" >&2
}

if [[ $# -lt 2 ]]; then
  usage
  exit 2
fi

GPU_INDEX="$1"
shift
if [[ ! "${GPU_INDEX}" =~ ^[0-9]+$ ]]; then
  echo "GPU_INDEX must be a non-negative integer (a GPU index as nvidia-smi shows it), got '${GPU_INDEX}'" >&2
  usage
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARK_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPOSITORY_ROOT="$(cd -- "${BENCHMARK_ROOT}/.." && pwd)"
ARTIFACTS="${ROBOTWIN_ARTIFACTS:-${BENCHMARK_ROOT}/artifacts}"
HF_CACHE="${ROBOTWIN_HF_CACHE:-${HOME}/.cache/huggingface}"
IMAGE="${ROBOTWIN_BENCHMARK_IMAGE:-anchorq-robotwin:latest}"

if ! IMAGE_ID="$(docker image inspect --format '{{.Id}}' "${IMAGE}" 2>/dev/null)"; then
  echo "Docker image ${IMAGE} not found. Build it with ${SCRIPT_DIR}/build.sh," >&2
  echo "or set ROBOTWIN_BENCHMARK_IMAGE to the image to use." >&2
  exit 2
fi
COMPILER_CACHE_ROOT="${ROBOTWIN_COMPILER_CACHE:-${HOME}/.cache/anchorq-robotwin/compiler}"
COMPILER_CACHE="${COMPILER_CACHE_ROOT}/${IMAGE_ID#sha256:}"

mkdir --parents "${ARTIFACTS}" "${HF_CACHE}" "${COMPILER_CACHE}"
ARTIFACTS="$(cd -- "${ARTIFACTS}" && pwd)"
HF_CACHE="$(cd -- "${HF_CACHE}" && pwd)"
COMPILER_CACHE="$(cd -- "${COMPILER_CACHE}" && pwd)"
for path in "${ARTIFACTS}" "${HF_CACHE}" "${COMPILER_CACHE}"; do
  if [[ "${path}" == *:* ]]; then
    echo "cannot mount ${path}: docker --volume paths must not contain ':'" >&2
    exit 2
  fi
done
USER_ID="$(id -u)"
GROUP_ID="$(id -g)"

DOCKER_ARGS=(
  run
  --rm
  --init
  --user "${USER_ID}:${GROUP_ID}"
  --gpus "device=${GPU_INDEX}"
  --ipc=host
  --env HOME=/tmp
  --env USER=robotwin
  --env LOGNAME=robotwin
  --env PYTHONUNBUFFERED=1
  --env HF_HOME=/cache/huggingface
  --env HF_LEROBOT_HOME=/cache/huggingface/lerobot
  --env TORCH_HOME=/tmp/torch
  --env TORCHINDUCTOR_CACHE_DIR=/cache/compiler/torchinductor
  --env TRITON_CACHE_DIR=/cache/compiler/triton
  --env TORCH_EXTENSIONS_DIR=/cache/compiler/torch_extensions
  --env WARP_CACHE_PATH=/cache/compiler/warp
  --env CUDA_CACHE_PATH=/cache/compiler/nv
  --env HF_TOKEN
  --env HF_ENDPOINT
  --env HF_HUB_OFFLINE
  --env PYTORCH_CUDA_ALLOC_CONF
  --env GIT_CONFIG_COUNT=2
  --env GIT_CONFIG_KEY_0=safe.directory
  --env GIT_CONFIG_VALUE_0=/opt/robotwin
  --env GIT_CONFIG_KEY_1=safe.directory
  --env GIT_CONFIG_VALUE_1=/opt/lerobot
  --env ROBOTWIN_ARTIFACTS=/artifacts
  --env "ROBOTWIN_BENCHMARK_IMAGE_ID=${IMAGE_ID}"
  --volume "${ARTIFACTS}:/artifacts"
  --volume "${HF_CACHE}:/cache/huggingface"
  --volume "${COMPILER_CACHE}:/cache/compiler"
)

if [[ -n "${ROBOTWIN_CONTAINER_NAME:-}" ]]; then
  if [[ ! "${ROBOTWIN_CONTAINER_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    echo "ROBOTWIN_CONTAINER_NAME may contain only letters, digits, '_', '.' and '-'" >&2
    exit 2
  fi
  DOCKER_ARGS+=(--name "${ROBOTWIN_CONTAINER_NAME}")
fi

if [[ -n "${ROBOTWIN_CPUS:-}" ]]; then
  if [[ ! "${ROBOTWIN_CPUS}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "ROBOTWIN_CPUS must be a number of CPUs, e.g. 20" >&2
    exit 2
  fi
  DOCKER_ARGS+=(--cpus "${ROBOTWIN_CPUS}")
fi
if [[ -n "${ROBOTWIN_MEMORY:-}" ]]; then
  if [[ ! "${ROBOTWIN_MEMORY}" =~ ^[0-9]+[bkmgBKMG]?$ ]]; then
    echo "ROBOTWIN_MEMORY must be a memory size, e.g. 180g" >&2
    exit 2
  fi
  DOCKER_ARGS+=(--memory "${ROBOTWIN_MEMORY}")
fi

if [[ -n "${ROBOTWIN_ENTRYPOINT:-}" ]]; then
  if [[ ! "${ROBOTWIN_ENTRYPOINT}" =~ ^[A-Za-z0-9_./-]+$ ]]; then
    echo "ROBOTWIN_ENTRYPOINT must be a program name or path, e.g. python" >&2
    exit 2
  fi
  DOCKER_ARGS+=(--entrypoint "${ROBOTWIN_ENTRYPOINT}")
fi

if [[ -n "${ROBOTWIN_CHECKPOINT:-}" ]]; then
  if [[ ! -d "${ROBOTWIN_CHECKPOINT}" ]]; then
    echo "ROBOTWIN_CHECKPOINT must be a checkpoint directory, got '${ROBOTWIN_CHECKPOINT}'" >&2
    exit 2
  fi
  CHECKPOINT="$(cd -- "${ROBOTWIN_CHECKPOINT}" && pwd)"
  if [[ "${CHECKPOINT}" == *:* ]]; then
    echo "cannot mount ${CHECKPOINT}: docker --volume paths must not contain ':'" >&2
    exit 2
  fi
  DOCKER_ARGS+=(--volume "${CHECKPOINT}:/checkpoint:ro")
fi

if [[ "${ROBOTWIN_MOUNT_SOURCE:-}" == 1 ]]; then
  if [[ "${BENCHMARK_ROOT}" == *:* || "${REPOSITORY_ROOT}" == *:* ]]; then
    echo "cannot mount the source tree: docker --volume paths must not contain ':'" >&2
    exit 2
  fi
  DOCKER_ARGS+=(
    --volume "${BENCHMARK_ROOT}/robotwin_benchmark:/opt/frs-robotwin-benchmark/robotwin_benchmark:ro"
    --volume "${BENCHMARK_ROOT}/configs:/opt/frs-robotwin-benchmark/configs:ro"
    --volume "${BENCHMARK_ROOT}/runtime:/opt/frs-robotwin-benchmark/runtime:ro"
    --volume "${BENCHMARK_ROOT}/pyproject.toml:/opt/frs-robotwin-benchmark/pyproject.toml:ro"
    --volume "${REPOSITORY_ROOT}/anchorq:/opt/anchorq-learning/anchorq:ro"
    --env PYTHONDONTWRITEBYTECODE=1
  )
fi

case "${ROBOTWIN_WANDB_ENABLED:-}" in
  1 | [Tt][Rr][Uu][Ee] | [Yy][Ee][Ss] | [Oo][Nn])
    DOCKER_ARGS+=(
      --env ROBOTWIN_WANDB_ENABLED
      --env ROBOTWIN_WANDB_PROJECT
      --env ROBOTWIN_WANDB_ENTITY
      --env ROBOTWIN_WANDB_GROUP
      --env ROBOTWIN_WANDB_RUN_NAME
      --env ROBOTWIN_WANDB_RUN_ID
      --env ROBOTWIN_WANDB_INIT_ATTEMPTS
      --env ROBOTWIN_WANDB_INIT_RETRY_SECONDS
      --env ROBOTWIN_WANDB_DIR=/artifacts/wandb
      --env WANDB_API_KEY
      --env WANDB_BASE_URL
      --env WANDB_ENTITY
      --env WANDB_PROJECT
      --env WANDB_MODE
    )
    ;;
  *) ;; # W&B off: no W&B variable or credential enters the container
esac

exec docker "${DOCKER_ARGS[@]}" "${IMAGE}" "$@"
