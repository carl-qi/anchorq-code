"""
Pi0 / pi0.5 integration utilities for AnchorQ and DSRL.

This module loads an openpi pi0 / pi0.5 LIBERO policy (JAX) and exposes it to
the PyTorch training code:

* ``extract_vlm_features``: VLM prefix features (DSRL observation features);
* ``pi0_infer_with_noise``: action decoding from an explicit initial noise
  (the DSRL actor's noise, or an AnchorQ candidate / particle);
* ``Pi0Wrapper.reverse_flow``: flow reversal from a reference action chunk back
  to its noise (FRS reference actions for the AnchorQ candidate bank).
"""

from typing import Dict, Any
import copy
import torch
import numpy as np
from openpi_client import image_tools


def load_pi0_policy(checkpoint_dir: str):
    """
    Load a pre-trained Pi0 policy from checkpoint directory.

    The openpi training config is chosen from the checkpoint path: ``pi05_libero``
    when it contains both "libero" and "pi05", otherwise ``pi0_libero`` when it
    contains "libero".

    Args:
        checkpoint_dir: Path to the Pi0 checkpoint directory

    Returns:
        Loaded Pi0 policy object (JAX-based) that can be called from PyTorch
    """
    from openpi.policies import policy_config
    from openpi.training import config

    # Determine which Pi0 version to load
    if "libero" in checkpoint_dir:
        if "pi05" in checkpoint_dir:
            pi0_config = config.get_config("pi05_libero")
        else:
            pi0_config = config.get_config("pi0_libero")
    else:
        raise ValueError(
            f"Invalid checkpoint directory: {checkpoint_dir} "
            "(only pi0 / pi0.5 LIBERO checkpoints are supported)"
        )

    # Create the trained policy
    policy = policy_config.create_trained_policy(pi0_config, checkpoint_dir)

    print(f"✓ Successfully loaded Pi0 policy from {checkpoint_dir}")

    return policy


def extract_vlm_features(pi0_policy, observations: Dict[str, Any]) -> torch.Tensor:
    """
    Extract VLM hidden states from Pi0's vision-language model.

    Args:
        pi0_policy: Loaded Pi0 policy object
        observations: Dictionary containing observation data
            - 'observation/image': np.ndarray of shape (B, 224, 224, 3)
            - 'observation/wrist_image': np.ndarray of shape (B, 224, 224, 3)
            - 'observation/state': np.ndarray of shape (B, 8)
            - 'prompt': List[str] or str - language instruction(s)

    Returns:
        vlm_features: torch.Tensor of shape (B, 2048) - VLM hidden states
    """
    # Call Pi0's get_prefix_rep to extract VLM features
    with torch.no_grad():
        # Pi0 returns JAX arrays, so we'll convert to PyTorch
        vlm_hidden_states, _ = pi0_policy.get_prefix_rep(observations)

        # Take the last token (sequence position -1)
        # Shape: (B, seq_len, 2048) -> (B, 2048)
        vlm_hidden_states = vlm_hidden_states[:, -1, :]

        # Convert JAX array to PyTorch tensor
        if hasattr(vlm_hidden_states, "__array__"):
            # Convert to numpy array, then to float32 to handle bfloat16
            vlm_hidden_states = np.array(vlm_hidden_states, dtype=np.float32)
            vlm_hidden_states = torch.from_numpy(vlm_hidden_states)
        elif not isinstance(vlm_hidden_states, torch.Tensor):
            vlm_hidden_states = torch.tensor(vlm_hidden_states, dtype=torch.float32)
        else:
            vlm_hidden_states = vlm_hidden_states.float()

    return vlm_hidden_states


def pi0_infer_with_noise(
    pi0_policy,
    observations: Dict[str, Any],
    noise: np.ndarray | None,
    solver: str = "euler",
) -> Dict[str, np.ndarray]:
    """
    Run Pi0 inference with injected noise (DSRL and AnchorQ steering).

    Args:
        pi0_policy: Loaded Pi0 policy object
        observations: Dictionary containing observation data (same format as extract_vlm_features)
        noise: noise to inject, either (B, noise_dim), repeated over the action
            horizon, or (B, T, noise_dim) with T <= action_horizon (shorter
            sequences are tiled along time). None runs plain pi0 sampling.
        solver: forward flow-decode scheme passed to ``Policy.infer``
            ("euler" default, or "heun").

    Returns:
        result: Dictionary containing:
            - 'actions': np.ndarray of shape (B, action_len, 7) - predicted robot actions
    """
    # Ensure noise is in the shape expected by Pi0.
    # Pi0's Policy.infer passes `noise` directly to `Pi0.sample_actions`,
    # which expects shape (B, action_horizon, action_dim).
    # The DSRL SAC actor outputs noise of shape (B, action_dim),
    # so we broadcast it along the action_horizon dimension.
    # Use Pi0 policy metadata to determine horizon and action_dim.
    # noise=None runs plain pi0 sampling.
    if noise is not None:
        horizon = getattr(pi0_policy, "action_horizon", None)
        if horizon is None:
            raise ValueError("Pi0 policy is missing `action_horizon` attribute; cannot reshape noise to (B, T, D).")
        if noise.ndim == 2:
            # Repeat noise along the time (horizon) axis.
            noise = np.repeat(noise[:, None, :], horizon, axis=1)
        elif noise.ndim == 3:
            if horizon - noise.shape[1] > 0:
                num_to_repeat = horizon - noise.shape[1]

                # Repeating the full existing noise sequence
                if num_to_repeat > 0:
                    # Repeat the entire noise sequence along the time axis to fill the gap
                    full_repeats = num_to_repeat // noise.shape[1]
                    remainder = num_to_repeat % noise.shape[1]

                    repeat_part = []
                    if full_repeats > 0:
                        repeat_part.append(np.tile(noise, (1, full_repeats, 1)))
                    if remainder > 0:
                        repeat_part.append(noise[:, :remainder, :])
                    if repeat_part:
                        repeated_noise = np.concatenate(repeat_part, axis=1)
                        noise = np.concatenate([noise, repeated_noise], axis=1)
            elif horizon - noise.shape[1] < 0:
                raise ValueError(
                    f"Pi0 noise must have ndim 2 or 3, with at most length {horizon} along the time axis, shape {noise.shape} "
                    "(after conversion to numpy)."
                )

    # Prepare inference kwargs. `solver` selects the forward flow-decode scheme
    # ("euler" default / "heun" 2nd-order); passed through to Policy.infer.
    infer_kwargs = {"noise": noise, "solver": solver}

    # Run Pi0 inference with noise injection
    result = pi0_policy.infer(observations, **infer_kwargs)

    # Convert actions to float32 to handle bfloat16 from JAX/TPU models
    if "actions" in result:
        result["actions"] = np.array(result["actions"], dtype=np.float32)

    return result


def preprocess_obs_for_pi0(raw_obs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Preprocess observations from LIBERO environment to Pi0 format.

    Args:
        raw_obs: Dictionary from LIBERO environment
            Keys may include: 'agentview_image', 'robot0_eye_in_hand_image',
                            'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos'

    Returns:
        pi0_obs: Dictionary in Pi0's expected format
    """

    # Helper function to convert quaternion to axis-angle
    def quat2axisangle(quat):
        """Convert quaternion to axis-angle representation"""
        import math

        # Clip quaternion
        if quat[3] > 1.0:
            quat[3] = 1.0
        elif quat[3] < -1.0:
            quat[3] = -1.0

        den = np.sqrt(1.0 - quat[3] * quat[3])
        if math.isclose(den, 0.0):
            return np.zeros(3)

        return (quat[:3] * 2.0 * math.acos(quat[3])) / den

    # Process images: flip both horizontally and vertically (Pi0 convention)
    img = np.ascontiguousarray(raw_obs["agentview_image"][::-1, ::-1])
    wrist_img = np.ascontiguousarray(raw_obs["robot0_eye_in_hand_image"][::-1, ::-1])

    # Resize and convert to uint8
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
    wrist_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist_img, 224, 224))

    # Process state: [eef_pos (3), eef_axis_angle (3), gripper_qpos (2)] = 8-dim
    if "robot0_eef_quat" in raw_obs:
        state = np.concatenate(
            [raw_obs["robot0_eef_pos"], quat2axisangle(raw_obs["robot0_eef_quat"]), raw_obs["robot0_gripper_qpos"]]
        )
    elif "robot0_eef_ori" in raw_obs:
        state = np.concatenate(
            [raw_obs["robot0_eef_pos"], raw_obs["robot0_eef_ori"], raw_obs["robot0_gripper_qpos"]]
        )
    else:
        raise ValueError(f"No eef orientation key found. Available keys: {raw_obs.keys()}")

    return {
        "observation/image": img,
        "observation/wrist_image": wrist_img,
        "observation/state": state,
        "prompt": raw_obs.get("prompt", raw_obs.get("language_instruction", "unknown task")),
    }


class Pi0Wrapper:
    """
    Wrapper class for Pi0 policy to manage state and provide clean interface.
    """

    def __init__(self, checkpoint_dir: str, device: str = "cuda"):
        """
        Initialize Pi0 wrapper.

        Args:
            checkpoint_dir: Path to Pi0 checkpoint
            device: PyTorch device (Pi0 itself runs in JAX, but this is for feature conversion)
        """
        self.policy = load_pi0_policy(checkpoint_dir)
        self.device = torch.device(device)

        # Freeze Pi0 - it should never be trained
        if hasattr(self.policy, "_model") and hasattr(self.policy._model, "parameters"):
            for param in self.policy._model.parameters():
                param.requires_grad = False

        print(f"✓ Pi0 wrapper initialized (device: {device})")

    def get_features(self, observations: Dict[str, Any]) -> torch.Tensor:
        """Extract VLM features from observations"""
        # copy the obs dict
        pi0_obs = copy.deepcopy(observations)
        for key, value in pi0_obs.items():
            pi0_obs[key] = self.resize_images_if_image(value)
        vlm_features = extract_vlm_features(self.policy, pi0_obs)
        return vlm_features.to(self.device)

    @property
    def action_horizon(self):
        return getattr(self.policy, "action_horizon", None)

    def resize_images_if_image(self, images: np.ndarray) -> np.ndarray:
        """Resize images to 224x224"""
        if isinstance(images, np.ndarray) and images.ndim == 4:
            return image_tools.resize_with_pad(images, 224, 224)
        if isinstance(images, torch.Tensor) and images.ndim == 4:
            return image_tools.resize_with_pad(images.cpu().numpy(), 224, 224)
        # not an image, return as is
        return images

    def infer(
        self,
        observations: Dict[str, Any],
        noise: np.ndarray,
        solver: str = "euler",
    ) -> Dict[str, np.ndarray]:
        """Run inference with noise steering.

        ``solver`` selects the forward flow-decode integration scheme:
        "euler" (default) or "heun" (2nd-order).
        """
        # first resize image
        for key, value in observations.items():
            observations[key] = self.resize_images_if_image(value)

        return pi0_infer_with_noise(self.policy, observations, noise, solver=solver)

    def reverse_flow(
        self,
        observations: Dict[str, Any],
        actions: np.ndarray,
        num_steps: int = 10,
        solver: str = "euler",
    ) -> np.ndarray:
        """Flow Reversal Steering: map a reference action chunk back to its noise.

        ``solver`` selects the reverse-flow integration scheme: "euler" (default)
        or "heun" (2nd-order).
        """
        for key, value in observations.items():
            observations[key] = self.resize_images_if_image(value)
        return self.policy.reverse_flow(observations, actions, num_steps=num_steps, solver=solver)
