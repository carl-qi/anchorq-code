# syntax=docker/dockerfile:1.7
#
# RoboTwin 2.0 runtime for the AnchorQ, DSRL and base pi0.5 experiments (see
# robotwin/README.md). Build it with robotwin/runtime/build.sh, which runs
#
#   docker build --build-context anchorq=<repository>/anchorq \
#       --file robotwin/runtime/Dockerfile --tag anchorq-robotwin:latest robotwin
#
# The build context is robotwin/ (filtered by robotwin/.dockerignore); the named
# context "anchorq" is the repository's anchorq/ package, which provides the RL
# algorithms. Every input is pinned: the base image by digest, the GitHub
# sources by commit, and the downloaded assets and tokenizer by SHA-256 in
# runtime.lock.yaml. CuRobo is cloned and compiled here; it is distributed
# under NVIDIA's non-commercial license, not this repository's.
#
# Layout of the image:
#   /opt/robotwin                RoboTwin (patched) with assets and CuRobo in envs/curobo
#   /opt/lerobot                 LeRobot (pi0.5 policy, patched RoboTwin wrapper)
#   /opt/frs-robotwin-benchmark  robotwin_benchmark, configs, runtime (editable install)
#   /opt/anchorq-learning        the anchorq package (on PYTHONPATH, not pip-installed)
#   /artifacts                   working directory; runtime/run.sh mounts outputs here
# The pi0.5 checkpoint and DINOv2 are not baked in: they are downloaded into the
# Hugging Face cache on first use (or mounted, see runtime/run.sh).

ARG BASE_IMAGE=huggingface/lerobot-gpu@sha256:bc777a43893be92d03eaffbf8a01c3c6ce3c6430b021b2348d9f79bcdee52ed7

# The anchorq sources without bytecode caches left by local test runs.
FROM ${BASE_IMAGE} AS anchorq-source
USER root
COPY --from=anchorq . /src/anchorq
RUN find /src/anchorq -name __pycache__ -prune -exec rm -rf {} + \
    && find /src/anchorq -name '*.py[cod]' -delete

FROM ${BASE_IMAGE}

ARG ROBOTWIN_REVISION=0008ae6800df9f75fc8de7098bacb01735fd8fd2
ARG LEROBOT_REVISION=7e241bd630a3719a56157a497ce5d08f244784f1
ARG CUROBO_REVISION=d64c4b005459db10c5dd867d8b30a87d5bda9bdb
ARG PYTORCH3D_REVISION=75ebeeaea0908c5527e7b1e305fbc7681382db47

ENV NVIDIA_DRIVER_CAPABILITIES=all \
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
    ROBOTWIN_ROOT=/opt/robotwin \
    LEROBOT_ROOT=/opt/lerobot \
    ASSETS_PATH=/opt/robotwin \
    PALIGEMMA_TOKENIZER_PATH=/opt/robotwin/.benchmark/paligemma_tokenizer.model \
    PYTHONPATH=/opt/frs-robotwin-benchmark:/opt/anchorq-learning:/opt/robotwin \
    ROBOTWIN_ARTIFACTS=/artifacts \
    TOKENIZERS_PARALLELISM=false

# The CUDA compiler for CuRobo, and Vulkan for SAPIEN's renderer: the ICD file
# points at the host driver's libGLX_nvidia.so.0, which the NVIDIA container
# toolkit mounts into the container (NVIDIA_DRIVER_CAPABILITIES=all). The
# driver's Vulkan library also needs NVIDIA's EGL vendor file, which is not
# installed here: SAPIEN points __EGL_VENDOR_LIBRARY_FILENAMES at its own copy
# when it is imported (sapien/_vulkan_tricks.py), as in the paper runs' image,
# so a bare `vulkaninfo` in the container can find no driver while SAPIEN renders.
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
         cuda-nvcc-12-8 cuda-cudart-dev-12-8 git libvulkan1 unzip vulkan-tools \
    && mkdir -p /usr/share/vulkan/icd.d \
    && printf '%s\n' \
       '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}' \
       > /usr/share/vulkan/icd.d/nvidia_icd.json \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --filter=blob:none --no-checkout \
        https://github.com/RoboTwin-Platform/RoboTwin.git ${ROBOTWIN_ROOT} \
    && git -C ${ROBOTWIN_ROOT} fetch --depth 1 origin ${ROBOTWIN_REVISION} \
    && git -C ${ROBOTWIN_ROOT} checkout --detach ${ROBOTWIN_REVISION} \
    && git clone --filter=blob:none --no-checkout \
        https://github.com/huggingface/lerobot.git ${LEROBOT_ROOT} \
    && git -C ${LEROBOT_ROOT} fetch --depth 1 origin ${LEROBOT_REVISION} \
    && git -C ${LEROBOT_ROOT} checkout --detach ${LEROBOT_REVISION} \
    && chown -R user_lerobot:user_lerobot ${ROBOTWIN_ROOT} ${LEROBOT_ROOT}

USER user_lerobot
RUN uv pip install --no-cache -e "${LEROBOT_ROOT}[pi]" \
    && uv pip install --no-cache \
       "sapien==3.0.0b1" "mplib==0.2.1" "transforms3d==0.4.2" \
       "trimesh==4.4.3" "open3d==0.19.0" "imageio==2.34.2" \
       "termcolor" "zarr" "pydantic" "h5py"

# Replace the base image's distro ffmpeg (an outdated Ubuntu universe build that
# vulnerability scanners flag) with the static ffmpeg 7.0.2 that imageio-ffmpeg
# (installed above) ships. RoboTwin only calls a bare `ffmpeg` to write videos
# (envs/_base_task.py, envs/utils/images_to_video.py); nothing installed depends
# on the apt package, and `ffprobe` is never called.
USER root
RUN set -eux; \
    FFMPEG_BIN="$(/lerobot/.venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"; \
    test -x "${FFMPEG_BIN}"; \
    apt-get purge -y ffmpeg; \
    apt-get autoremove -y; \
    rm -rf /var/lib/apt/lists/*; \
    ln -sf "${FFMPEG_BIN}" /usr/local/bin/ffmpeg; \
    ! dpkg-query -W ffmpeg 2>/dev/null; \
    ffmpeg -hide_banner -version | head -1
USER user_lerobot

RUN uv pip install --no-cache --no-build-isolation \
       "git+https://github.com/facebookresearch/pytorch3d.git@${PYTORCH3D_REVISION}"

# CuRobo (IK for the anchors) with warp-lang 1.11.1, the release current at the
# pinned commit; later warp releases drop the warp.torch API it uses.
# TORCH_CUDA_ARCH_LIST: the GPU architectures its CUDA kernels are compiled for
# (Volta to Hopper). For a newer GPU add its compute capability, e.g.
#   robotwin/runtime/build.sh --build-arg TORCH_CUDA_ARCH_LIST="8.0;9.0;10.0"
ARG TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0"
RUN git -C ${ROBOTWIN_ROOT}/envs clone --no-checkout \
       https://github.com/NVlabs/curobo.git curobo \
    && git -C ${ROBOTWIN_ROOT}/envs/curobo fetch --depth 1 origin ${CUROBO_REVISION} \
    && git -C ${ROBOTWIN_ROOT}/envs/curobo checkout --detach ${CUROBO_REVISION} \
    && cd ${ROBOTWIN_ROOT}/envs/curobo \
    && TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
       uv pip install -e . "warp-lang==1.11.1" --no-build-isolation --no-cache

RUN uv pip install --no-cache "sentencepiece==0.2.0"

# OpenPI's public PaliGemma SentencePiece model (pi0.5 prompts), so that no
# access to a gated Hugging Face repository is needed.
COPY --chown=user_lerobot:user_lerobot runtime/runtime.lock.yaml /tmp/runtime.lock.yaml
COPY --chown=user_lerobot:user_lerobot runtime/prepare_tokenizer.py /tmp/prepare_tokenizer.py
RUN python /tmp/prepare_tokenizer.py \
       --lock /tmp/runtime.lock.yaml \
       --output ${PALIGEMMA_TOKENIZER_PATH}

# RoboTwin's embodiment and object assets (about 4 GB, from Hugging Face).
COPY --chown=user_lerobot:user_lerobot runtime/prepare_assets.py /tmp/prepare_assets.py
RUN python /tmp/prepare_assets.py \
       --robotwin-root ${ROBOTWIN_ROOT} \
       --lock /tmp/runtime.lock.yaml \
    && cd ${ROBOTWIN_ROOT} \
    && python script/update_embodiment_config_path.py

COPY --chown=user_lerobot:user_lerobot runtime/apply_upstream_patches.py /tmp/apply_upstream_patches.py
RUN python /tmp/apply_upstream_patches.py

# wandb is pinned to the version of the paper runs (the base image ships an older one).
RUN uv pip install --no-cache \
       "loguru>=0.7,<1" \
       "Pillow>=10,<13" \
       "wandb==0.28.0"

# anchorq has its own pyproject for the LIBERO stack (Python 3.11); this image
# is Python 3.12, so the package is put on PYTHONPATH instead of installed.
COPY --from=anchorq-source --chown=user_lerobot:user_lerobot /src/anchorq /opt/anchorq-learning/anchorq
COPY --chown=user_lerobot:user_lerobot . /opt/frs-robotwin-benchmark
RUN uv pip install --no-cache --no-deps -e /opt/frs-robotwin-benchmark \
    && python -c "from curobo.types.math import Pose; from robotwin_benchmark import __version__; from anchorq.algorithms.frs_candidate_q import FRSCandidateQ; print(Pose.__name__, FRSCandidateQ.__name__, __version__)"

WORKDIR /artifacts
ENTRYPOINT ["robotwin-benchmark"]
CMD ["--help"]
