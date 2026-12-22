"""DINOv2 image-embedding helper used by the observation wrappers.

Adapted from ``robometer.utils.embedding_utils.compute_video_embeddings`` in the
Robometer project (MIT License). The numerics are unchanged.

The critics in this repository consume frozen DINOv2 ``pooler_output`` features.
Trained critics are sensitive to the exact input pipeline, so the preprocessing
here is intentionally minimal and fixed:

* float frames in [0, 1] are converted with ``(x * 255).astype(np.uint8)``;
* every frame goes through ``PIL.Image.fromarray`` and the Hugging Face image
  processor (``return_tensors="pt"``);
* the forward pass runs under ``torch.no_grad()`` and, on CUDA, fp16 autocast;
* the ``pooler_output`` of each batch is moved to the CPU and concatenated.

Online frames go through this function (``envs/dino_wrapper.py``). Warmstart
demo frames are embedded by ``SerialRunner`` through a separate tensor path.
The two paths differ slightly; this matches the code of the original runs, so
keep both as they are.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def compute_video_embeddings(
    frames_array: np.ndarray,
    dinov2_model,
    dinov2_processor,
    batch_size: int = 32,
    use_autocast: bool = True,
    use_tqdm: bool = False,
) -> torch.Tensor:
    """Embed a stack of frames ``(T, H, W, C)`` into a ``(T, D)`` CPU tensor."""
    if dinov2_model is None or dinov2_processor is None:
        raise ValueError("compute_video_embeddings requires a DINOv2 model and processor.")

    device = next(dinov2_model.parameters()).device
    autocast = torch.amp.autocast(device_type="cuda", enabled=use_autocast and torch.cuda.is_available())

    starts = range(0, frames_array.shape[0], batch_size)
    if use_tqdm:
        from tqdm import tqdm

        starts = tqdm(starts)

    chunks = []
    with torch.no_grad(), autocast:
        for start in starts:
            batch = frames_array[start : start + batch_size]
            if batch.dtype != np.uint8:
                batch = (batch * 255).astype(np.uint8)
            inputs = dinov2_processor(images=[Image.fromarray(frame) for frame in batch], return_tensors="pt")
            inputs = {key: value.to(device, non_blocking=True) for key, value in inputs.items()}
            chunks.append(dinov2_model(**inputs).pooler_output.cpu())
    return torch.cat(chunks, dim=0)
