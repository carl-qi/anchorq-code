"""LeRobot pi0.5 adapter with an explicit action-chunk contract."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .metadata import CHECKPOINT_FILES, TOKENIZER_FILE, sha256_file
from .tokenizer import PaliGemmaSentencePieceTokenizer
from .types import ACTION_DIM, RobotObservation

CHECKPOINT_CAMERA_KEYS = {
    "head_camera": "observation.images.cam_high",
    "left_camera": "observation.images.cam_left_wrist",
    "right_camera": "observation.images.cam_right_wrist",
}


class PolicyContractError(RuntimeError):
    """Raised when the checkpoint or LeRobot API does not match the pinned contract."""


def verify_checkpoint_files(
    checkpoint_path: str | Path,
    expected_files: dict[str, dict[str, Any]],
) -> None:
    path = Path(checkpoint_path)
    if set(expected_files) != set(CHECKPOINT_FILES):
        raise PolicyContractError("Checkpoint lock does not match the pi0.5 artifact contract")
    for name in CHECKPOINT_FILES:
        artifact = path / name
        if not artifact.is_file():
            raise PolicyContractError(f"Checkpoint {path} is missing {name}")
        expected = expected_files[name]
        actual_size = artifact.stat().st_size
        if actual_size != int(expected["size"]):
            raise PolicyContractError(f"Checkpoint {name} size mismatch: {actual_size} != {expected['size']}")
        actual_hash = sha256_file(artifact)
        if actual_hash != expected["sha256"]:
            raise PolicyContractError(f"Checkpoint {name} sha256 mismatch: {actual_hash} != {expected['sha256']}")


def verify_tokenizer_file(
    tokenizer_path: str | Path,
    expected: dict[str, Any],
) -> Path:
    path = Path(tokenizer_path).resolve()
    if expected.get("name") != TOKENIZER_FILE or path.name != TOKENIZER_FILE:
        raise PolicyContractError(f"Tokenizer path must end in {TOKENIZER_FILE}")
    if not path.is_file():
        raise PolicyContractError(f"Tokenizer artifact is missing: {path}")
    actual_size = path.stat().st_size
    if actual_size != int(expected["size"]):
        raise PolicyContractError(f"Tokenizer size mismatch: {actual_size} != {expected['size']}")
    actual_hash = sha256_file(path)
    if actual_hash != expected["sha256"]:
        raise PolicyContractError(f"Tokenizer sha256 mismatch: {actual_hash} != {expected['sha256']}")
    return path


def resolve_checkpoint(
    model_id: str,
    revision: str,
    expected_files: dict[str, dict[str, Any]],
) -> Path:
    local_path = Path(model_id).expanduser()
    if local_path.exists():
        resolved = local_path.resolve()
        verify_checkpoint_files(resolved, expected_files)
        return resolved

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise PolicyContractError("huggingface_hub is required to resolve the checkpoint") from exc
    path = snapshot_download(
        repo_id=model_id,
        revision=revision,
        allow_patterns=list(CHECKPOINT_FILES),
    )
    resolved = Path(path).resolve()
    verify_checkpoint_files(resolved, expected_files)
    return resolved


class LeRobotPi05Policy:
    """Load SidneyXie/pi05_robotwin and emit unnormalized 14-D action chunks."""

    def __init__(
        self,
        *,
        model_id: str,
        revision: str,
        device: str,
        action_chunk_size: int,
        inference_steps: int,
        compile_model: bool,
        expected_files: dict[str, dict[str, Any]],
        tokenizer_path: str | Path,
        expected_tokenizer: dict[str, Any],
    ):
        try:
            import torch
            from lerobot.configs import PreTrainedConfig
            from lerobot.policies.pi05 import PI05Policy
            from lerobot.processor import (
                PolicyProcessorPipeline,
                batch_to_transition,
                policy_action_to_transition,
                transition_to_batch,
                transition_to_policy_action,
            )
        except ImportError as exc:
            raise PolicyContractError(
                "LeRobot pi0.5 dependencies are unavailable. Use the pinned benchmark runtime."
            ) from exc

        self._torch = torch
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.action_chunk_size = action_chunk_size
        self.checkpoint_path = resolve_checkpoint(model_id, revision, expected_files)
        self.tokenizer_path = verify_tokenizer_file(tokenizer_path, expected_tokenizer)

        config = PreTrainedConfig.from_pretrained(str(self.checkpoint_path))
        config.device = device
        config.compile_model = compile_model
        config.num_inference_steps = inference_steps

        if int(config.chunk_size) != action_chunk_size:
            raise PolicyContractError(
                f"Checkpoint chunk_size={config.chunk_size}, protocol expects {action_chunk_size}"
            )
        output_shape = tuple(config.output_features["action"].shape)
        if output_shape != (ACTION_DIM,):
            raise PolicyContractError(f"Checkpoint action shape is {output_shape}, expected ({ACTION_DIM},)")
        expected_images = set(CHECKPOINT_CAMERA_KEYS.values())
        if set(config.image_features) != expected_images:
            raise PolicyContractError(
                f"Checkpoint image keys are {sorted(config.image_features)}, expected {sorted(expected_images)}"
            )

        self.noise_dim = int(config.max_action_dim)
        self.policy = PI05Policy.from_pretrained(
            str(self.checkpoint_path),
            config=config,
            strict=True,
        )
        self.policy.eval()
        self._verify_loaded_weight()
        self.action_mean, self.action_std = self._load_normalization(
            "action",
            expected_shape=(ACTION_DIM,),
        )
        self.state_mean, self.state_std = self._load_normalization(
            "observation.state",
            expected_shape=(ACTION_DIM,),
        )
        try:
            tokenizer = PaliGemmaSentencePieceTokenizer(self.tokenizer_path)
        except (RuntimeError, ValueError) as exc:
            raise PolicyContractError("Could not initialize the PaliGemma SentencePiece tokenizer") from exc
        self.preprocessor = PolicyProcessorPipeline.from_pretrained(
            pretrained_model_name_or_path=self.checkpoint_path,
            config_filename="policy_preprocessor.json",
            overrides={
                "device_processor": {"device": device},
                "tokenizer_processor": {"tokenizer_name": None, "tokenizer": tokenizer},
            },
            to_transition=batch_to_transition,
            to_output=transition_to_batch,
        )
        self.postprocessor = PolicyProcessorPipeline.from_pretrained(
            pretrained_model_name_or_path=self.checkpoint_path,
            config_filename="policy_postprocessor.json",
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        )
        self.config = config

    def _verify_loaded_weight(self) -> None:
        """Catch PI05Policy.from_pretrained returning a random model after a load error."""
        try:
            from safetensors import safe_open

            key = "model.action_in_proj.bias"
            with safe_open(
                str(self.checkpoint_path / "model.safetensors"),
                framework="pt",
                device="cpu",
            ) as checkpoint:
                expected = checkpoint.get_tensor(key)
            actual = self.policy.state_dict()[key].detach().cpu()
        except Exception as exc:
            raise PolicyContractError("Could not verify loaded pi0.5 checkpoint weights") from exc
        if not self._torch.equal(actual, expected):
            raise PolicyContractError(
                "Loaded pi0.5 weights do not match model.safetensors; LeRobot may have returned an uninitialized model"
            )

    def _load_normalization(
        self,
        feature_name: str,
        *,
        expected_shape: tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        try:
            from safetensors import safe_open

            path = (
                self.checkpoint_path
                / "policy_preprocessor_step_3_normalizer_processor.safetensors"
            )
            with safe_open(str(path), framework="pt", device="cpu") as stats:
                mean = stats.get_tensor(f"{feature_name}.mean").numpy()
                std = stats.get_tensor(f"{feature_name}.std").numpy()
        except Exception as exc:
            raise PolicyContractError(
                f"Could not load pi0.5 {feature_name} mean/std normalization statistics"
            ) from exc
        mean = np.ascontiguousarray(mean, dtype=np.float32)
        std = np.ascontiguousarray(std, dtype=np.float32)
        if mean.shape != expected_shape or std.shape != expected_shape:
            raise PolicyContractError(
                f"Checkpoint {feature_name} normalization statistics must have "
                f"shape {expected_shape}, got mean={mean.shape}, std={std.shape}"
            )
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise PolicyContractError(
                f"Checkpoint {feature_name} normalization is non-finite"
            )
        if np.any(std <= 0.0):
            raise PolicyContractError(
                f"Checkpoint {feature_name} normalization has non-positive "
                "standard deviations"
            )
        return mean, std

    def reset(self) -> None:
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    def _raw_policy_batch(
        self,
        observations: Sequence[RobotObservation],
        actions: np.ndarray | None = None,
    ) -> dict[str, Any]:
        torch = self._torch
        if not observations:
            raise PolicyContractError("At least one observation is required")

        batch: dict[str, Any] = {
            "observation.state": torch.from_numpy(
                np.stack(
                    [
                        np.ascontiguousarray(observation.state, dtype=np.float32)
                        for observation in observations
                    ]
                )
            ),
            "task": [observation.instruction for observation in observations],
        }
        if actions is not None:
            action_array = np.asarray(actions, dtype=np.float32)
            expected = (len(observations), self.action_chunk_size, ACTION_DIM)
            if action_array.shape != expected:
                raise PolicyContractError(
                    f"Reference actions must have shape {expected}, got {action_array.shape}"
                )
            if not np.isfinite(action_array).all():
                raise PolicyContractError("Reference actions contain non-finite values")
            batch["action"] = torch.from_numpy(np.ascontiguousarray(action_array))
        if batch["observation.state"].shape != (len(observations), ACTION_DIM):
            raise PolicyContractError(
                f"Expected state batch shape ({len(observations)}, {ACTION_DIM}), "
                f"got {tuple(batch['observation.state'].shape)}"
            )

        for source_key, target_key in CHECKPOINT_CAMERA_KEYS.items():
            images = []
            for observation in observations:
                image = observation.images.get(source_key)
                if image is None:
                    raise PolicyContractError(f"Missing policy camera {source_key!r}")
                image_array = np.asarray(image)
                if image_array.ndim != 3 or image_array.shape[-1] != 3:
                    raise PolicyContractError(
                        f"Camera {source_key!r} has invalid shape {image_array.shape}"
                    )
                images.append(np.ascontiguousarray(image_array, dtype=np.uint8))
            try:
                image_batch = np.stack(images)
            except ValueError as exc:
                raise PolicyContractError(
                    f"Camera {source_key!r} images do not have a common shape"
                ) from exc
            image_tensor = torch.from_numpy(image_batch)
            batch[target_key] = image_tensor.permute(0, 3, 1, 2).float().div_(255.0)
        return batch

    def _predict_normalized_chunk(
        self,
        processed: dict[str, Any],
        noise: np.ndarray | None,
        batch_size: int,
    ):
        if noise is None:
            return self.policy.predict_action_chunk(processed)

        noise_array = np.asarray(noise, dtype=np.float32)
        if noise_array.ndim == 2 and batch_size == 1:
            noise_array = noise_array[None, ...]
        expected = (batch_size, self.action_chunk_size, self.noise_dim)
        if noise_array.shape != expected:
            raise PolicyContractError(f"Noise must have shape {expected}, got {noise_array.shape}")
        noise_tensor = self._torch.from_numpy(np.ascontiguousarray(noise_array)).to(self.device)

        # LeRobot exposes deterministic noise on PI05Pytorch.sample_actions but
        # not on the high-level policy. Keep the private-API dependency here.
        images, image_masks = self.policy._preprocess_images(processed)
        tokens = processed["observation.language.tokens"]
        masks = processed["observation.language.attention_mask"]
        normalized = self.policy.model.sample_actions(
            images,
            image_masks,
            tokens,
            masks,
            noise=noise_tensor,
            num_steps=int(self.config.num_inference_steps),
        )
        return normalized[..., :ACTION_DIM]

    def predict_chunks(
        self,
        observations: Sequence[RobotObservation],
        noise: np.ndarray | None = None,
    ) -> np.ndarray:
        batch_size = len(observations)
        processed = self.preprocessor(self._raw_policy_batch(observations))
        with self._torch.inference_mode():
            normalized = self._predict_normalized_chunk(
                processed,
                noise,
                batch_size,
            )
            actions = self.postprocessor(normalized)
        result = actions.detach().cpu().float().numpy()
        expected = (batch_size, self.action_chunk_size, ACTION_DIM)
        if result.shape != expected:
            raise PolicyContractError(
                f"Policy returned chunk batch shape {result.shape}, expected {expected}"
            )
        if not np.isfinite(result).all():
            raise PolicyContractError("Policy returned non-finite actions")
        return np.ascontiguousarray(result, dtype=np.float32)

    def reverse_flow(
        self,
        observations: Sequence[RobotObservation],
        reference_actions: np.ndarray,
        *,
        num_steps: int = 10,
    ) -> np.ndarray:
        """Map raw 14-D reference chunks to PI0.5's padded latent space.

        This follows the same Euler reversal used by the LIBERO FRS wrapper:
        normalize and pad the raw action, cache the observation prefix once,
        then integrate ``x <- x + dt * v_theta(x, t)`` from t=0 to t=1.
        """
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 0:
            raise PolicyContractError("num_steps must be a positive integer")
        batch_size = len(observations)
        processed = self.preprocessor(
            self._raw_policy_batch(observations, actions=reference_actions)
        )

        try:
            from lerobot.policies.common.vla_utils import (
                make_att_2d_masks,
                prepare_attention_masks_4d,
            )
        except ImportError as exc:
            raise PolicyContractError(
                "Pinned LeRobot PI0.5 flow utilities are unavailable"
            ) from exc

        with self._torch.inference_mode():
            images, image_masks = self.policy._preprocess_images(processed)
            tokens = processed["observation.language.tokens"]
            masks = processed["observation.language.attention_mask"]
            model = self.policy.model
            x_t = self.policy.prepare_action(processed)

            expected = (
                batch_size,
                self.action_chunk_size,
                self.noise_dim,
            )
            if tuple(x_t.shape) != expected:
                raise PolicyContractError(
                    f"Normalized padded references have shape {tuple(x_t.shape)}, "
                    f"expected {expected}"
                )

            prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
                images,
                image_masks,
                tokens,
                masks,
            )
            prefix_att_2d_masks = make_att_2d_masks(
                prefix_pad_masks,
                prefix_att_masks,
            )
            prefix_position_ids = self._torch.cumsum(prefix_pad_masks, dim=1) - 1
            prefix_att_2d_masks_4d = prepare_attention_masks_4d(
                prefix_att_2d_masks
            )
            language_model = (
                model.paligemma_with_expert.paligemma.model.language_model
            )
            language_model.config._attn_implementation = "eager"
            _, past_key_values = model.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d,
                position_ids=prefix_position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )

            dt = 1.0 / float(num_steps)
            for step in range(num_steps):
                timestep = self._torch.full(
                    (batch_size,),
                    step * dt,
                    dtype=x_t.dtype,
                    device=x_t.device,
                )
                velocity = model.denoise_step(
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=past_key_values,
                    x_t=x_t,
                    timestep=timestep,
                )
                x_t = x_t + dt * velocity

        result = x_t.detach().cpu().float().numpy()
        if result.shape != expected:
            raise PolicyContractError(
                f"Reverse flow returned shape {result.shape}, expected {expected}"
            )
        if not np.isfinite(result).all():
            raise PolicyContractError("Reverse flow returned non-finite latent actions")
        return np.ascontiguousarray(result, dtype=np.float32)

    def predict_chunk(
        self,
        observation: RobotObservation,
        noise: np.ndarray | None = None,
    ) -> np.ndarray:
        return self.predict_chunks([observation], noise=noise)[0]
