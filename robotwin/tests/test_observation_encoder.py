from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from robotwin_benchmark.observation_encoder import (
    DINO_EMBEDDING_DIM,
    DINO_FEATURE_DIM,
    DINO_MODEL_ID,
    DINO_MODEL_REVISION,
    DinoStateObservationEncoder,
)
from robotwin_benchmark.types import CAMERA_NAMES, RobotObservation


class _FakeProcessor:
    def __init__(self) -> None:
        self.camera_values = []

    def __call__(self, *, images, return_tensors):
        assert return_tensors == "pt"
        self.camera_values = [int(np.asarray(image)[0, 0, 0]) for image in images]
        return {
            "pixel_values": torch.tensor(
                self.camera_values,
                dtype=torch.float32,
            )[:, None]
        }


class _FakeDino(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=DINO_FEATURE_DIM)
        self.anchor = torch.nn.Parameter(torch.ones(()))

    def forward(self, pixel_values):
        return SimpleNamespace(
            pooler_output=pixel_values.repeat(1, DINO_FEATURE_DIM)
            + self.anchor * 0.0
        )


def _observation(
    camera_offset: int,
    normalized_state: float,
    mean: np.ndarray,
    std: np.ndarray,
) -> RobotObservation:
    return RobotObservation(
        images={
            name: np.full(
                (8, 10, 3),
                camera_offset + camera_index * 64,
                dtype=np.uint8,
            )
            for camera_index, name in enumerate(CAMERA_NAMES)
        },
        state=mean + normalized_state * std,
        instruction="handover block",
    )


def test_dino_encoder_preserves_camera_order_and_normalizes_state_without_clipping():
    mean = np.linspace(-1.0, 1.0, 14, dtype=np.float32)
    std = np.linspace(0.1, 1.4, 14, dtype=np.float32)
    processor = _FakeProcessor()
    model = _FakeDino()
    encoder = DinoStateObservationEncoder(
        model_id=DINO_MODEL_ID,
        revision=DINO_MODEL_REVISION,
        device="cpu",
        state_mean=mean,
        state_std=std,
        model=model,
        processor=processor,
    )

    encoded = encoder.encode(
        [
            _observation(0, 10.0, mean, std),
            _observation(1, -3.0, mean, std),
        ]
    )

    assert processor.camera_values == [0, 64, 128, 1, 65, 129]
    assert encoder.embedding_dim == DINO_EMBEDDING_DIM
    assert not model.training
    assert not model.anchor.requires_grad
    np.testing.assert_allclose(encoded[0]["robot_state"], 10.0, atol=1e-5)
    np.testing.assert_allclose(encoded[1]["robot_state"], -3.0, atol=1e-5)
    first_blocks = encoded[0]["dino_embedding"].reshape(
        len(CAMERA_NAMES),
        DINO_FEATURE_DIM,
    )
    np.testing.assert_allclose(first_blocks[0], 0.0)
    np.testing.assert_allclose(first_blocks[1], 64.0)
    np.testing.assert_allclose(first_blocks[2], 128.0)
