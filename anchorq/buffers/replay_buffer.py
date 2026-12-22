import random
import numpy as np
from typing import List, Callable

from anchorq.buffers.base_replay_buffer import BaseReplayBuffer, Transition


class ReplayBuffer(BaseReplayBuffer):
    """
    A basic replay buffer for storing and sampling experience transitions.
    Supports both simple and dictionary observations.
    """

    def __init__(
        self,
        capacity: int = 100000,
        remove_obs_keys: List[str] = None,
        post_transforms: List[Callable] = None,
        sampler=None,
    ):
        super().__init__(
            remove_obs_keys=remove_obs_keys,
            post_transforms=post_transforms,
            sampler=sampler,
        )
        self.capacity = capacity
        self.buffer = [None] * capacity
        self._size = 0
        self._write_pos = 0
        # Buffer positions of warmstart-demo transitions (episode_id == -1
        # sentinel). Used by BC-regularization terms (e.g. DSRL SAC) to
        # sample a separate demo batch alongside the main replay batch.
        self._demo_indices: List[int] = []

    def _add(
        self,
        obs,
        action,
        reward,
        next_obs,
        done,
        truncated,
        episode_id=None,
        step_in_episode=None,
        timestamp=None,
        info=None,
        **kwargs,
    ):
        """Add a single transition to the buffer."""
        obs = {k: v for k, v in obs.items() if k not in self.remove_obs_keys}
        next_obs = {k: v for k, v in next_obs.items() if k not in self.remove_obs_keys}
        transition = Transition(
            obs=obs,
            action=action,
            reward=reward,
            next_obs=next_obs,
            done=done,
            truncated=truncated,
            episode_id=episode_id,
            step_in_episode=step_in_episode,
            timestamp=timestamp,
            info=dict(info) if info is not None else None,
        )

        self.buffer[self._write_pos] = transition
        # Track warmstart-demo transitions (episode_id == -1) so BC-regularization
        # can sample them uniformly for a separate loss term.
        if episode_id == -1:
            self._demo_indices.append(int(self._write_pos))

        self._write_pos = (self._write_pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample_indices(self, batch_size: int, sampler=None) -> List[int]:
        """Return random buffer-position indices for O(batch_size) sampling."""
        if self._size < batch_size:
            return random.choices(range(self._size), k=batch_size)
        return random.sample(range(self._size), batch_size)

    def transitions_from_indices(self, indices) -> List[Transition]:
        """Fetch transitions by their buffer-position indices."""
        return [self.buffer[i] for i in indices]

    def sample_demo(self, batch_size: int, device: str = None, dtype=None):
        """Uniformly sample a batch of warmstart-demo transitions with replacement.

        Returns None if no demo transitions were added (episode_id != -1). Used
        by BC-regularization terms; skips the sampler / post_transforms so the
        demo batch is identical every training step in expectation.
        """
        if not self._demo_indices:
            return None
        idx_arr = np.array(self._demo_indices, dtype=np.int64)
        sampled_idx = np.random.choice(idx_arr, size=batch_size, replace=True)
        transitions = self.transitions_from_indices(sampled_idx.tolist())
        if self.post_transforms:
            from anchorq.utils.transition_utilities import (
                batch_transitions,
                unbatch_transitions,
                apply_transforms_batched,
            )
            _batched = batch_transitions(transitions)
            _batched_out = apply_transforms_batched(_batched, self.post_transforms)
            transitions = unbatch_transitions(_batched_out)
        batch = self._batch_transitions(transitions)
        if batch:
            batch = self._convert_batch_to_tensors(batch, device, dtype)
        return batch

    def get_all_transitions(self) -> List[Transition]:
        """Get all transitions in the buffer in insertion order."""
        if self._size < self.capacity:
            return self.buffer[: self._size]
        return self.buffer[self._write_pos :] + self.buffer[: self._write_pos]

    def __len__(self):
        """Return the current size of the buffer."""
        return self._size

    def size(self):
        """Return the current size of the buffer."""
        return self._size

    def is_empty(self):
        """Check if the buffer is empty."""
        return self._size == 0

    def clear(self):
        """Clear all transitions from the buffer."""
        self.buffer = [None] * self.capacity
        self._size = 0
        self._write_pos = 0
