"""Prioritized experience replay + n-step Bellman transitions.

Used by AnchorQ (FRS Candidate-Q) for its discrete-candidate Q-learning updates.

Wraps ``ReplayBuffer`` with a proportional sum-tree PER (Schaul et al. 2016) and
accumulates n-step transitions inside ``add`` (Sutton & Barto ch. 7).

Design notes:
- ``add`` receives raw single-step transitions from the rollout worker. We keep
  a small deque per episode; once it fills to ``n_step`` (or the episode ends),
  we emit an n-step transition whose reward is sum_{k=0..n-1} gamma^k r_k, whose
  next_obs / done come from the terminal transition of the window, and whose
  action = a_0 (the action taken at the start of the window).
- On episode end (done or truncated), we flush the remaining <n-step transitions
  with the correct partial horizon.
- Priorities are stored in a numpy-backed sum tree keyed by the buffer's current
  ``_write_pos``; when the underlying buffer overwrites a slot, we simply reset
  that slot's priority to the max seen so far so the new sample gets sampled
  quickly (standard PER convention).
- We expose ``sample_prioritized(batch_size, beta)`` returning ``(batch,
  indices, is_weights)``. ``update_priorities`` takes those indices back with new
  TD errors.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from anchorq.buffers.replay_buffer import ReplayBuffer


class _SumMinTree:
    """Fixed-capacity binary tree tracking sum and min of leaf priorities."""

    def __init__(self, capacity: int):
        # Round up capacity to the next power of two for a balanced tree.
        self.capacity = capacity
        self.tree_size = 1
        while self.tree_size < capacity:
            self.tree_size *= 2
        self.sum_tree = np.zeros(2 * self.tree_size, dtype=np.float64)
        self.min_tree = np.full(2 * self.tree_size, np.inf, dtype=np.float64)

    def _propagate(self, idx: int):
        parent = idx // 2
        while parent >= 1:
            left = 2 * parent
            right = left + 1
            self.sum_tree[parent] = self.sum_tree[left] + self.sum_tree[right]
            self.min_tree[parent] = min(self.min_tree[left], self.min_tree[right])
            parent //= 2

    def set(self, leaf_idx: int, priority: float):
        idx = leaf_idx + self.tree_size
        self.sum_tree[idx] = priority
        self.min_tree[idx] = priority if priority > 0 else np.inf
        self._propagate(idx)

    def total(self) -> float:
        return float(self.sum_tree[1])

    def min(self) -> float:
        m = float(self.min_tree[1])
        return m if np.isfinite(m) else 0.0

    def find_prefix_sum(self, prefix: float) -> int:
        idx = 1
        while idx < self.tree_size:
            left = 2 * idx
            if self.sum_tree[left] >= prefix:
                idx = left
            else:
                prefix -= self.sum_tree[left]
                idx = left + 1
        return idx - self.tree_size


class PrioritizedReplayBuffer(ReplayBuffer):
    """Proportional PER + n-step return wrapper around ReplayBuffer.

    Overrides ``add`` to accumulate n-step transitions and ``sample`` semantics
    via new ``sample_prioritized`` / ``update_priorities`` methods. The
    algorithm should call those explicitly rather than the base ``sample``.
    """

    def __init__(
        self,
        capacity: int = 100_000,
        n_step: int = 3,
        gamma: float = 0.99,
        alpha: float = 0.5,
        remove_obs_keys=None,
        post_transforms=None,
        **kwargs,
    ):
        super().__init__(
            capacity=capacity,
            remove_obs_keys=remove_obs_keys,
            post_transforms=post_transforms,
            **kwargs,
        )
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self._tree = _SumMinTree(capacity)
        self._max_priority = 1.0

        # Per-episode n-step queues. Each entry stores a *dict* with the raw
        # single-step transition data we need to synthesize n-step transitions.
        # Keyed by episode_id (falls back to None).
        self._episode_windows: Dict[Any, deque] = {}
        # _demo_indices is inherited from ReplayBuffer. PER's _push_to_underlying
        # forwards episode_id, so demo transitions (episode_id == -1) are
        # recorded automatically when the base _add fires.

    # ------------------------------------------------------------------ n-step
    def _push_to_underlying(
        self,
        window: List[Dict[str, Any]],
        emit_len: int,
    ):
        """Emit a synthetic n-step transition from the first ``emit_len``
        entries of ``window`` and forward it to the parent ReplayBuffer.

        Reward: sum gamma^k * r_k for k in [0, emit_len).
        next_obs / done / truncated: from window[emit_len-1].
        n_step_gamma stored in info (gamma^emit_len).
        """
        assert emit_len > 0
        first = window[0]
        last = window[emit_len - 1]
        reward = 0.0
        cum_gamma = 1.0
        early_terminal = False
        for k in range(emit_len):
            reward += cum_gamma * float(window[k]["reward"])
            cum_gamma *= self.gamma
            if window[k]["done"] or window[k]["truncated"]:
                early_terminal = True
                break
        # If terminal happened before emit_len steps, we cannot use next_obs
        # beyond that point; use the terminal step's next_obs.
        if early_terminal:
            # Effective horizon is index of first terminal + 1
            for k in range(emit_len):
                if window[k]["done"] or window[k]["truncated"]:
                    last = window[k]
                    cum_gamma = self.gamma ** (k + 1)
                    break

        info = dict(first.get("info") or {})
        info["n_step_gamma"] = cum_gamma  # gamma^effective_horizon
        info["n_step_horizon"] = int(np.log(max(cum_gamma, 1e-12)) / np.log(max(self.gamma, 1e-12))) if self.gamma < 1.0 else emit_len
        # Per-transition metadata (e.g. the warmstart demo's candidate index) is
        # inherited from ``first``, the credited decision.

        # Assign priority BEFORE super()._add so we know the write_pos.
        write_pos = self._write_pos
        super()._add(
            obs=first["obs"],
            action=first["action"],
            reward=reward,
            next_obs=last["next_obs"],
            done=last["done"],
            truncated=last["truncated"],
            episode_id=first.get("episode_id"),
            step_in_episode=first.get("step_in_episode"),
            timestamp=first.get("timestamp"),
        )
        # After _add, the transition sits at buffer position ``write_pos``.
        # Attach n-step gamma info to the stored transition.
        tr = self.buffer[write_pos]
        if tr.info is None:
            tr.info = {}
        tr.info.update(info)
        # Give the new leaf the current max priority so it gets sampled soon.
        self._tree.set(write_pos, self._max_priority ** self.alpha)

    def add(self, obs, action, reward, next_obs, done, truncated, **kwargs):
        # Move to CPU exactly like the base implementation to avoid device leaks.
        from anchorq.utils.gpu_utils import move_to_device

        obs = move_to_device(obs, "cpu")
        action = move_to_device(action, "cpu")
        reward = move_to_device(reward, "cpu")
        next_obs = move_to_device(next_obs, "cpu")
        done = move_to_device(done, "cpu")
        truncated = move_to_device(truncated, "cpu")

        episode_id = kwargs.get("episode_id")
        step_in_episode = kwargs.get("step_in_episode")

        # Drop obs keys as in ReplayBuffer._add.
        obs_clean = {k: v for k, v in obs.items() if k not in self.remove_obs_keys}
        next_obs_clean = {k: v for k, v in next_obs.items() if k not in self.remove_obs_keys}

        entry = {
            "obs": obs_clean,
            "action": action,
            "reward": float(reward),
            "next_obs": next_obs_clean,
            "done": bool(done),
            "truncated": bool(truncated),
            "episode_id": episode_id,
            "step_in_episode": step_in_episode,
            "timestamp": kwargs.get("timestamp"),
            "info": kwargs.get("info"),
        }

        win = self._episode_windows.setdefault(episode_id, deque())
        win.append(entry)

        # If the window is full, emit a full-horizon n-step transition.
        if len(win) >= self.n_step:
            self._push_to_underlying(list(win), emit_len=self.n_step)
            win.popleft()

        # On episode end, flush the remaining <n-step transitions.
        if entry["done"] or entry["truncated"]:
            while len(win) > 0:
                self._push_to_underlying(list(win), emit_len=len(win))
                win.popleft()
            self._episode_windows.pop(episode_id, None)

    # -------------------------------------------------------------- prioritized
    def sample_prioritized(
        self,
        batch_size: int,
        beta: float,
        device: Optional[str] = None,
        dtype=None,
    ) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        """Sample a prioritized batch. Returns (batch, indices, is_weights).

        ``batch`` follows the ReplayBuffer convention: dict of tensors on
        ``device`` if provided (else numpy). ``indices`` are buffer-slot ints;
        pass them back to ``update_priorities`` after training.
        """
        assert self._size > 0, "buffer empty"
        total = self._tree.total()
        if total <= 0.0:
            # Fall back to uniform if no priorities have been set yet.
            indices = np.random.randint(0, self._size, size=batch_size)
        else:
            segment = total / batch_size
            indices = np.empty(batch_size, dtype=np.int64)
            for i in range(batch_size):
                mass = np.random.uniform(segment * i, segment * (i + 1))
                idx = self._tree.find_prefix_sum(mass)
                # Guard against tiny numerical overshoot into empty slots.
                if idx >= self._size:
                    idx = np.random.randint(0, self._size)
                indices[i] = idx

        # IS weights: w_i = (N * P(i))^-beta / max_j w_j
        priorities = np.zeros(batch_size, dtype=np.float64)
        for i, idx in enumerate(indices):
            leaf = idx + self._tree.tree_size
            priorities[i] = float(self._tree.sum_tree[leaf])
        probs = priorities / max(total, 1e-12)
        is_weights = (self._size * np.clip(probs, 1e-12, None)) ** (-beta)
        is_weights = is_weights / max(is_weights.max(), 1e-12)

        # Gather transitions.
        transitions = self.transitions_from_indices(indices.tolist())

        # Apply post-transforms as in ReplayBuffer.sample.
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
        # Attach n-step gamma per sample from stored info.
        n_step_gamma = np.array(
            [
                (t.info or {}).get("n_step_gamma", self.gamma ** self.n_step)
                for t in transitions
            ],
            dtype=np.float32,
        )
        batch["n_step_gamma"] = n_step_gamma

        return batch, indices, is_weights.astype(np.float32)

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        priorities = np.asarray(priorities, dtype=np.float64)
        # Clip and add small epsilon for numerical stability (Schaul 2016).
        priorities = np.abs(priorities) + 1e-6
        for i, p in zip(indices, priorities):
            self._max_priority = max(self._max_priority, float(p))
            self._tree.set(int(i), float(p) ** self.alpha)
