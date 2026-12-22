"""
Success-Failure Replay Buffer

A replay buffer that automatically routes trajectories to separate success and failure buffers
based on episode outcomes. Useful for analyzing performance, curriculum learning, or sampling
strategies that differentiate between successful and unsuccessful episodes.

The buffer temporarily stores transitions until an episode completes, then routes the entire
episode to either the success_buffer or failure_buffer based on the terminal info.
"""

import numpy as np
from typing import List, Dict, Any
from collections import defaultdict
from loguru import logger

from anchorq.buffers.base_replay_buffer import BaseReplayBuffer, Transition


class SuccessFailureReplayBuffer(BaseReplayBuffer):
    """
    A replay buffer that separates successful and unsuccessful trajectories.

    Transitions are temporarily stored until an episode completes. Once an episode ends,
    all its transitions are routed to either success_buffer or failure_buffer based on
    the success indicator in the terminal info.

    Args:
        success_buffer: Buffer to store successful episode transitions
        failure_buffer: Buffer to store unsuccessful episode transitions
        sample_ratio: Ratio for sampling from success_buffer vs failure_buffer (default 0.5 for 50/50)
        remove_obs_keys: List of keys to remove from the observation
        sampler: Default sampler for this buffer
    """

    def __init__(
        self,
        success_buffer: BaseReplayBuffer,
        failure_buffer: BaseReplayBuffer,
        sample_ratio: float = 0.5,
        remove_obs_keys: List[str] = None,
        sampler=None,
    ):
        super().__init__(
            remove_obs_keys=remove_obs_keys,
            sampler=sampler,
        )

        self.success_buffer = success_buffer
        self.failure_buffer = failure_buffer
        self.sample_ratio = sample_ratio

        # Temporary storage for incomplete episodes
        # Maps episode_id -> list of (obs, action, reward, next_obs, done, truncated, kwargs)
        self._pending_episodes = defaultdict(list)

        # Statistics
        self.stats = {
            "total_episodes": 0,
            "successful_episodes": 0,
            "failed_episodes": 0,
            "pending_episodes": 0,
        }

        # Validate sample ratio
        if not 0.0 <= sample_ratio <= 1.0:
            raise ValueError("sample_ratio must be between 0.0 and 1.0")

    def _add(self, obs, action, reward, next_obs, done, truncated, **kwargs):
        """
        Add a transition to temporary storage until episode completes.

        Args:
            obs: Observation
            action: Action taken
            reward: Reward received
            next_obs: Next observation
            done: Whether episode is done
            truncated: Whether episode was truncated
            **kwargs: Additional data (must include episode_id)
        """
        episode_id = kwargs.get("episode_id", None)
        if episode_id is None:
            raise ValueError("episode_id must be provided in kwargs for SuccessFailureReplayBuffer")

        # Store transition in pending episodes
        self._pending_episodes[episode_id].append(
            {
                "obs": obs,
                "action": action,
                "reward": reward,
                "next_obs": next_obs,
                "done": done,
                "truncated": truncated,
                "kwargs": kwargs.copy(),
            }
        )

        # If episode is done, check for success info and route to appropriate buffer
        if done or truncated:
            # Extract success information from the terminal transition kwargs
            success = self._determine_success(episode_id, kwargs)
            self._finalize_episode(episode_id, success)

    def _determine_success(self, episode_id: Any, terminal_kwargs: Dict[str, Any]) -> bool:
        """
        Determine if an episode was successful from the 'is_success' or 'success'
        key of the terminal transition kwargs.

        Args:
            episode_id: Episode identifier
            terminal_kwargs: kwargs from the terminal transition

        Returns:
            True if episode was successful, False otherwise
        """
        if "is_success" in terminal_kwargs:
            return bool(terminal_kwargs["is_success"])
        if "success" in terminal_kwargs:
            return bool(terminal_kwargs["success"])

        # Default to failure if no success info found
        logger.debug(f"No success info found for episode {episode_id}, marking as failure")
        return False

    def _finalize_episode(self, episode_id: Any, success: bool):
        """
        Move ALL transitions from a completed episode to the appropriate buffer.

        This method routes ENTIRE EPISODES (all transitions) to either success_buffer
        or failure_buffer based on the episode outcome.

        Args:
            episode_id: Episode identifier
            success: Whether the episode was successful
        """
        if episode_id not in self._pending_episodes:
            logger.warning(f"Tried to finalize unknown episode {episode_id}")
            return

        transitions = self._pending_episodes[episode_id]
        episode_length = len(transitions)
        target_buffer = self.success_buffer if success else self.failure_buffer
        buffer_name = "SUCCESS" if success else "FAILURE"

        # Add ALL transitions from this episode to the target buffer
        for transition_data in transitions:
            target_buffer.add(
                obs=transition_data["obs"],
                action=transition_data["action"],
                reward=transition_data["reward"],
                next_obs=transition_data["next_obs"],
                done=transition_data["done"],
                truncated=transition_data["truncated"],
                **transition_data["kwargs"],
            )

        # Update statistics
        self.stats["total_episodes"] += 1
        if success:
            self.stats["successful_episodes"] += 1
        else:
            self.stats["failed_episodes"] += 1

        # Log episode routing for verification
        logger.debug(
            f"[SuccessFailureBuffer] Episode {episode_id} ({episode_length} transitions) → {buffer_name} buffer"
        )

        # Clean up
        del self._pending_episodes[episode_id]

        self.stats["pending_episodes"] = len(self._pending_episodes)

        # Log periodically
        if self.stats["total_episodes"] % 100 == 0:
            self._log_statistics()

    def _log_statistics(self):
        """Log buffer statistics."""
        total = self.stats["total_episodes"]
        if total == 0:
            return

        success_rate = self.stats["successful_episodes"] / total * 100
        logger.info(
            f"[SuccessFailureReplayBuffer] Episodes: {total} | "
            f"Success: {self.stats['successful_episodes']} ({success_rate:.1f}%) | "
            f"Failure: {self.stats['failed_episodes']} | "
            f"Pending: {self.stats['pending_episodes']} | "
            f"Success buffer: {len(self.success_buffer)} | "
            f"Failure buffer: {len(self.failure_buffer)}"
        )

    def get_all_transitions(self) -> List[Transition]:
        """Get all transitions from both buffers."""
        all_transitions = []
        all_transitions.extend(self.success_buffer.get_all_transitions())
        all_transitions.extend(self.failure_buffer.get_all_transitions())
        return all_transitions

    def __len__(self):
        """Return the total size of both buffers (excludes pending transitions)."""
        return len(self.success_buffer) + len(self.failure_buffer)

    def size(self):
        """Return the total size of both buffers (excludes pending transitions)."""
        return len(self.success_buffer) + len(self.failure_buffer)

    def is_empty(self):
        """Check if both buffers are empty."""
        return self.success_buffer.is_empty() and self.failure_buffer.is_empty()

    def clear(self):
        """Clear both buffers and pending episodes."""
        self.success_buffer.clear()
        self.failure_buffer.clear()
        self._pending_episodes.clear()
        self.stats = {
            "total_episodes": 0,
            "successful_episodes": 0,
            "failed_episodes": 0,
            "pending_episodes": 0,
        }

    def get_buffer_sizes(self) -> Dict[str, int]:
        """Get the sizes of both buffers and pending episodes."""
        return {
            "success_buffer_size": len(self.success_buffer),
            "failure_buffer_size": len(self.failure_buffer),
            "pending_transitions": sum(len(ep) for ep in self._pending_episodes.values()),
            "pending_episodes": len(self._pending_episodes),
            "total_size": len(self),
        }

    def get_statistics(self) -> Dict[str, Any]:
        """Get detailed statistics about the buffer."""
        stats = self.stats.copy()
        stats.update(self.get_buffer_sizes())

        if stats["total_episodes"] > 0:
            stats["success_rate"] = stats["successful_episodes"] / stats["total_episodes"]
        else:
            stats["success_rate"] = 0.0

        return stats

    def sample(
        self,
        batch_size: int,
        device: str = None,
        dtype=None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Sample from both buffers according to sample_ratio and concatenate the batches.
        """
        if self.is_empty():
            return {}

        active_sampler = self.sampler

        # Calculate samples from each buffer
        samples_success = int(batch_size * self.sample_ratio)
        samples_failure = batch_size - samples_success

        # Sample from each buffer
        batch_success = self._sample_from_buffer(
            self.success_buffer, samples_success, active_sampler, device, dtype, **kwargs
        )
        batch_failure = self._sample_from_buffer(
            self.failure_buffer, samples_failure, active_sampler, device, dtype, **kwargs
        )

        # Fallback if one buffer failed
        if not batch_success and not batch_failure:
            return {}
        elif not batch_success:
            # Compensate with more from failure buffer
            remaining = batch_size - len(batch_failure.get("reward", []))
            if remaining > 0:
                extra = self._sample_from_buffer(
                    self.failure_buffer, remaining, active_sampler, device, dtype, **kwargs
                )
                batch_success = extra
        elif not batch_failure:
            # Compensate with more from success buffer
            remaining = batch_size - len(batch_success.get("reward", []))
            if remaining > 0:
                extra = self._sample_from_buffer(
                    self.success_buffer, remaining, active_sampler, device, dtype, **kwargs
                )
                batch_failure = extra

        return self._combine_batches(batch_success, batch_failure)

    def _sample_from_buffer(self, buffer, batch_size, sampler, device, dtype, **kwargs):
        """Sample from a single buffer with error handling."""
        if batch_size <= 0 or buffer.is_empty():
            return {}
        try:
            return buffer.sample(
                batch_size=batch_size,
                sampler=sampler or buffer.sampler,
                device=device,
                dtype=dtype,
                **kwargs,
            )
        except Exception as e:
            logger.warning(f"Buffer sampling failed: {e}")
            return {}

    def _combine_batches(self, batch_1: Dict[str, Any], batch_2: Dict[str, Any]) -> Dict[str, Any]:
        """Combine two batched samples into one."""
        if not batch_1:
            return self._fix_dtypes(batch_2)
        if not batch_2:
            return self._fix_dtypes(batch_1)

        combined = {}
        for key in set(batch_1.keys()) | set(batch_2.keys()):
            val_1, val_2 = batch_1.get(key), batch_2.get(key)

            if val_1 is None:
                combined[key] = val_2
            elif val_2 is None:
                combined[key] = val_1
            elif key in ["obs", "next_obs"]:
                combined[key] = self._combine_dicts(val_1, val_2)
            else:
                combined[key] = self._concat(val_1, val_2)

        return self._fix_dtypes(combined)

    def _combine_dicts(self, dict_1: Dict[str, Any], dict_2: Dict[str, Any]) -> Dict[str, Any]:
        """Combine observation dictionaries."""
        combined = {}
        for key in set(dict_1.keys()) | set(dict_2.keys()):
            val_1, val_2 = dict_1.get(key), dict_2.get(key)

            if val_1 is None:
                combined[key] = val_2
            elif val_2 is None:
                combined[key] = val_1
            else:
                combined[key] = self._concat(val_1, val_2)
        return combined

    def _concat(self, arr_1: Any, arr_2: Any) -> Any:
        """Concatenate arrays/tensors, converting bools to float."""
        import torch

        # Convert to same type and concatenate
        if isinstance(arr_1, torch.Tensor) and isinstance(arr_2, torch.Tensor):
            if arr_1.dtype == torch.bool:
                arr_1 = arr_1.float()
            if arr_2.dtype == torch.bool:
                arr_2 = arr_2.float()

            # Check for dimension mismatch and raise informative error
            if arr_1.ndim != arr_2.ndim:
                raise ValueError(
                    f"Cannot concatenate tensors with different dimensions. "
                    f"arr_1.shape={arr_1.shape}, arr_2.shape={arr_2.shape}. "
                    f"This likely indicates a bug in buffer sampling logic."
                )

            return torch.cat([arr_1, arr_2], dim=0)
        elif isinstance(arr_1, np.ndarray) and isinstance(arr_2, np.ndarray):
            if arr_1.dtype == np.bool_:
                arr_1 = arr_1.astype(np.float32)
            if arr_2.dtype == np.bool_:
                arr_2 = arr_2.astype(np.float32)

            # Check for dimension mismatch and raise informative error
            if arr_1.ndim != arr_2.ndim:
                raise ValueError(
                    f"Cannot concatenate arrays with different dimensions. "
                    f"arr_1.shape={arr_1.shape}, arr_2.shape={arr_2.shape}. "
                    f"This likely indicates a bug in buffer sampling logic."
                )

            return np.concatenate([arr_1, arr_2], axis=0)
        elif isinstance(arr_1, list) and isinstance(arr_2, list):
            return arr_1 + arr_2
        else:
            # Convert mixed types to numpy
            if isinstance(arr_1, torch.Tensor):
                arr_1 = arr_1.cpu().numpy()
            if isinstance(arr_2, torch.Tensor):
                arr_2 = arr_2.cpu().numpy()
            arr_1, arr_2 = np.asarray(arr_1), np.asarray(arr_2)
            if arr_1.dtype == np.bool_:
                arr_1 = arr_1.astype(np.float32)
            if arr_2.dtype == np.bool_:
                arr_2 = arr_2.astype(np.float32)
            return np.concatenate([arr_1, arr_2], axis=0)

    def _fix_dtypes(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Fix dtypes and apply base buffer logic."""
        if not batch or "done" not in batch or "truncated" not in batch:
            return batch

        import torch

        done, truncated = batch["done"], batch["truncated"]

        # Convert bools to float
        if isinstance(done, torch.Tensor) and done.dtype == torch.bool:
            done = done.float()
        elif isinstance(done, np.ndarray) and done.dtype == np.bool_:
            done = done.astype(np.float32)

        if isinstance(truncated, torch.Tensor) and truncated.dtype == torch.bool:
            truncated = truncated.float()
        elif isinstance(truncated, np.ndarray) and truncated.dtype == np.bool_:
            truncated = truncated.astype(np.float32)

        # Apply base buffer logic: done = done * (1 - truncated)
        batch["done"] = done * (1 - truncated)
        batch["truncated"] = truncated

        return batch
