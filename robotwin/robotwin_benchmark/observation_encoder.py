"""LIBERO-style visual and proprioceptive features for RoboTwin RL."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any

import numpy as np

from .types import ACTION_DIM, CAMERA_NAMES, RobotObservation

DINO_MODEL_ID = "facebook/dinov2-small"
DINO_MODEL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DINO_FEATURE_DIM = 384
DINO_EMBEDDING_DIM = len(CAMERA_NAMES) * DINO_FEATURE_DIM
DINO_EMBEDDING_KEY = "dino_embedding"
ROBOT_STATE_KEY = "robot_state"
ROBOT_STATE_NORMALIZATION = "checkpoint_mean_std"


class ObservationEncodingError(RuntimeError):
    """Raised when the frozen observation encoder violates its contract."""


class DinoStateObservationEncoder:
    """Encode policy cameras with frozen DINOv2 and normalize robot state.

    The visual path mirrors LIBERO's DINO wrapper: one ``pooler_output`` vector
    per camera, concatenated in the policy camera order. RoboTwin's 14-D state
    uses the exact mean/std statistics stored in the PI0.5 checkpoint
    preprocessor.
    """

    def __init__(
        self,
        *,
        model_id: str,
        revision: str,
        device: str | Any,
        state_mean: np.ndarray,
        state_std: np.ndarray,
        model: Any | None = None,
        processor: Any | None = None,
    ) -> None:
        try:
            import torch
        except ImportError as exc:
            raise ObservationEncodingError(
                "PyTorch is required for DINOv2 observation encoding"
            ) from exc

        if model_id != DINO_MODEL_ID:
            raise ObservationEncodingError(
                f"RoboTwin steering requires {DINO_MODEL_ID!r}, got {model_id!r}"
            )
        if revision != DINO_MODEL_REVISION:
            raise ObservationEncodingError(
                "RoboTwin steering requires the pinned DINOv2 revision "
                f"{DINO_MODEL_REVISION}, got {revision!r}"
            )

        self._torch = torch
        self.model_id = model_id
        self.revision = revision
        self.device = torch.device(device)
        self.state_mean = self._validate_state_stats(state_mean, "mean")
        self.state_std = self._validate_state_stats(state_std, "std")
        if np.any(self.state_std <= 0.0):
            raise ObservationEncodingError(
                "PI0.5 state normalization has non-positive standard deviations"
            )

        if model is None or processor is None:
            try:
                from transformers import AutoImageProcessor, AutoModel
            except ImportError as exc:
                raise ObservationEncodingError(
                    "transformers is required for DINOv2 observation encoding"
                ) from exc
            if processor is None:
                processor = AutoImageProcessor.from_pretrained(
                    model_id,
                    revision=revision,
                )
            if model is None:
                model = AutoModel.from_pretrained(
                    model_id,
                    revision=revision,
                )

        self.processor = processor
        self.model = model.to(self.device)
        self.model.eval()
        parameters = getattr(self.model, "parameters", None)
        if callable(parameters):
            for parameter in parameters():
                parameter.requires_grad_(False)

        hidden_size = int(
            getattr(getattr(self.model, "config", None), "hidden_size", 0)
        )
        if hidden_size != DINO_FEATURE_DIM:
            raise ObservationEncodingError(
                f"{DINO_MODEL_ID} hidden size must be {DINO_FEATURE_DIM}, "
                f"got {hidden_size}"
            )
        self.embedding_dim = len(CAMERA_NAMES) * hidden_size

    @staticmethod
    def _validate_state_stats(value: np.ndarray, label: str) -> np.ndarray:
        array = np.ascontiguousarray(value, dtype=np.float32)
        if array.shape != (ACTION_DIM,):
            raise ObservationEncodingError(
                f"PI0.5 state normalization {label} must have shape "
                f"({ACTION_DIM},), got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ObservationEncodingError(
                f"PI0.5 state normalization {label} contains non-finite values"
            )
        return array

    @staticmethod
    def _camera_image(
        observation: RobotObservation,
        camera_name: str,
    ):
        try:
            from PIL import Image
        except ImportError as exc:
            raise ObservationEncodingError(
                "Pillow is required for DINOv2 observation encoding"
            ) from exc

        image = observation.images.get(camera_name)
        if image is None:
            raise ObservationEncodingError(
                f"Observation is missing camera {camera_name!r}"
            )
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ObservationEncodingError(
                f"Camera {camera_name!r} has invalid shape {array.shape}"
            )
        if array.dtype != np.uint8:
            if not np.isfinite(array).all():
                raise ObservationEncodingError(
                    f"Camera {camera_name!r} contains non-finite values"
                )
            array = np.clip(array, 0, 255).astype(np.uint8)
        return Image.fromarray(np.ascontiguousarray(array), mode="RGB")

    def encode(
        self,
        observations: Sequence[RobotObservation],
    ) -> list[dict[str, np.ndarray]]:
        """Return normalized state and concatenated DINO features per lane."""
        if not observations:
            raise ObservationEncodingError(
                "At least one observation is required for DINOv2 encoding"
            )

        images = [
            self._camera_image(observation, camera_name)
            for observation in observations
            for camera_name in CAMERA_NAMES
        ]
        inputs = self.processor(images=images, return_tensors="pt")
        if not isinstance(inputs, dict):
            inputs = dict(inputs)
        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }
        autocast = (
            self._torch.autocast(device_type="cuda", dtype=self._torch.float16)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with self._torch.inference_mode(), autocast:
            outputs = self.model(**inputs)
            embeddings = getattr(outputs, "pooler_output", None)
        if embeddings is None:
            raise ObservationEncodingError(
                "DINOv2 model output is missing pooler_output"
            )

        expected_rows = len(observations) * len(CAMERA_NAMES)
        if tuple(embeddings.shape) != (expected_rows, DINO_FEATURE_DIM):
            raise ObservationEncodingError(
                "DINOv2 pooler output must have shape "
                f"({expected_rows}, {DINO_FEATURE_DIM}), got "
                f"{tuple(embeddings.shape)}"
            )
        visual = (
            embeddings.detach()
            .float()
            .cpu()
            .numpy()
            .reshape(len(observations), self.embedding_dim)
        )
        states = np.stack(
            [
                np.ascontiguousarray(observation.state, dtype=np.float32)
                for observation in observations
            ]
        )
        if states.shape != (len(observations), ACTION_DIM):
            raise ObservationEncodingError(
                "Robot state batch must have shape "
                f"({len(observations)}, {ACTION_DIM}), got {states.shape}"
            )
        normalized_states = (states - self.state_mean) / self.state_std
        if (
            not np.isfinite(visual).all()
            or not np.isfinite(normalized_states).all()
        ):
            raise ObservationEncodingError(
                "Encoded observation contains non-finite values"
            )

        return [
            {
                ROBOT_STATE_KEY: np.ascontiguousarray(
                    normalized_states[index],
                    dtype=np.float32,
                ),
                DINO_EMBEDDING_KEY: np.ascontiguousarray(
                    visual[index],
                    dtype=np.float32,
                ),
            }
            for index in range(len(observations))
        ]

    def metadata(self) -> dict[str, Any]:
        return {
            "keys": [ROBOT_STATE_KEY, DINO_EMBEDDING_KEY],
            "visual": {
                "model": self.model_id,
                "revision": self.revision,
                "pooling": "pooler_output",
                "camera_order": list(CAMERA_NAMES),
                "feature_dim_per_camera": DINO_FEATURE_DIM,
                "embedding_dim": self.embedding_dim,
                "frozen": True,
            },
            "robot_state": {
                "shape": [ACTION_DIM],
                "normalization": "(state - checkpoint_mean) / checkpoint_std",
                "statistics_source": (
                    "PI0.5 policy_preprocessor observation.state mean/std"
                ),
                "clipped": False,
            },
        }


def create_observation_encoder(
    config: Any,
    policy: Any,
    device: str | Any,
) -> DinoStateObservationEncoder:
    """Construct the benchmark's shared frozen observation encoder."""
    return DinoStateObservationEncoder(
        model_id=config.dinov2_model,
        revision=config.dinov2_revision,
        device=device,
        state_mean=policy.state_mean,
        state_std=policy.state_std,
    )
