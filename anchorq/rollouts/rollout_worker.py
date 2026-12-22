import torch
import numpy as np
import gymnasium as gym
from typing import Dict, Any
from anchorq.modules.base.modeling_actor import BaseActor
from anchorq.utils.gpu_utils import move_to_device, convert_to_tensor


class RolloutWorker:
    """
    Clean, simple rollout worker for collecting environment data.

    Supports:
    - Step-based or episode-based collection
    - Stateful policies (via ``actor.get_initial_state``)
    - Multi-environment parallelization
    """

    def __init__(
        self,
        env: gym.Env,
        buffer,
        actor: BaseActor = None,
        num_rollouts: int = 1,
        num_envs: int = 1,
        device: torch.device = torch.device("cpu"),
        count_by: str = "episode",  # 'step' or 'episode'
    ):
        self.env = env
        self.buffer = buffer
        self.actor = actor
        self.num_rollouts = num_rollouts
        self.num_envs = num_envs
        self.device = device
        self.count_by = count_by

        # State tracking
        self.recent_obs = None
        self.actor_state = None

        # Episode metrics
        self.episode_tracker = EpisodeTracker(num_envs)
        self.episode_tracker.reset()

        self.total_episodes = 0
        self._episode_ids = list(range(num_envs))
        self._next_episode_id = num_envs

    def run(self, can_train=True) -> Dict[str, float]:
        """Main rollout loop."""
        # Reset for new rollout
        num_steps = 0
        num_episodes = 0

        while self.should_continue(num_steps, num_episodes):
            # Get observations
            if self.recent_obs is None:
                obs, _ = self.env.reset()
                self.actor_state = self.get_initial_actor_state()
            else:
                obs = self.recent_obs

            obs_tensor = convert_to_tensor(obs)
            obs_tensor = move_to_device(obs_tensor, self.device)

            actions, self.actor_state = self.actor.act(
                obs_tensor, actor_state=self.actor_state, deterministic=False
            )
            actions = actions.detach().cpu().numpy()
            next_obs, rewards, dones, truncateds, infos = self.env.step(actions)
            # Process each environment
            for i in range(self.num_envs):
                if not self.should_collect_from_env(i):
                    continue

                # Extract data for this environment
                obs_i = self.extract_env_data(obs, i)
                next_obs_i = self.extract_env_data(next_obs, i)
                action_i = self.process_action(actions[i])
                reward_i = float(rewards[i])
                done_i = bool(dones[i])
                truncated_i = bool(truncateds[i])

                # Get info safely
                info_i = self.extract_env_info(infos, i)

                # Extract success info (if episode is done/truncated)
                success_info = {}
                if done_i or truncated_i:
                    # Pass success indicators from info to buffer
                    if "is_success" in info_i:
                        success_info["is_success"] = info_i["is_success"]
                    elif "success" in info_i:
                        success_info["success"] = info_i["success"]

                # Add to buffer
                # Forward step_in_episode if the env reports one (None otherwise).
                step_in_episode = info_i.get("step_in_episode", None)
                if step_in_episode is not None:
                    # Convert to Python int if it's a numpy array/scalar (numpy types aren't hashable)
                    if hasattr(step_in_episode, "item"):
                        step_in_episode = int(step_in_episode.item())
                    else:
                        step_in_episode = int(step_in_episode)
                self.buffer.add(
                    obs=obs_i,
                    action=action_i,
                    reward=reward_i,
                    next_obs=next_obs_i,
                    done=done_i,
                    truncated=truncated_i,
                    episode_id=self._episode_ids[i],
                    step_in_episode=step_in_episode,
                    info=None,
                    **success_info,
                )

                # Update episode tracking
                self.episode_tracker.add_step(i, reward_i, info_i, done_i, truncated_i)
                num_steps += 1
                
                if done_i or truncated_i:
                    self.episode_tracker.end_episode(i)
                    self.reset_actor_state_for_env(i)
                    num_episodes += 1
                    self.total_episodes += 1
                    self._advance_episode_id(i)

            reset_mask = np.logical_or(dones, truncateds).astype(np.bool_)
            if getattr(self.env, "supports_partial_reset", False) and np.any(
                reset_mask
            ):
                self.recent_obs, _ = self.env.reset(
                    options={"reset_mask": reset_mask}
                )
            else:
                self.recent_obs = next_obs

        return self.episode_tracker.get_metrics()

    def update_actor(self, actor: BaseActor):
        """Update actor and reset its state."""
        self.actor = actor
        self.actor_state = self.get_initial_actor_state()

    def should_continue(self, num_steps: int, num_episodes: int) -> bool:
        """Check if we should continue collecting data."""
        if self.num_rollouts == -1:
            return True

        if self.count_by == "step":
            return num_steps < self.num_rollouts
        else:  # episode
            return num_episodes < self.num_rollouts

    def should_collect_from_env(self, env_idx: int) -> bool:
        """Check if we should collect data from this environment."""
        if self.count_by == "step" or self.num_rollouts == -1:
            return True
        return self.episode_tracker.episodes_collected[env_idx] < self.num_rollouts

    def extract_env_data(self, batched_data, env_idx: int):
        """Extract data for a specific environment from batched format."""
        if isinstance(batched_data, dict):
            return {key: value[env_idx] for key, value in batched_data.items()}
        else:
            return batched_data[env_idx]

    def extract_env_info(self, infos, env_idx: int) -> Dict[str, Any]:
        """Convert list or Gymnasium vector infos to one lane's dictionary."""
        if infos is None:
            return {}
        if isinstance(infos, list):
            if env_idx < len(infos) and infos[env_idx] is not None:
                return infos[env_idx]
            return {}
        if not isinstance(infos, dict):
            return {}

        out = {}
        for key, value in infos.items():
            if key.startswith("_"):
                continue
            mask = infos.get(f"_{key}")
            if (
                isinstance(mask, np.ndarray)
                and mask.shape == (self.num_envs,)
                and not bool(mask[env_idx])
            ):
                continue
            if (
                isinstance(value, np.ndarray)
                and value.ndim >= 1
                and value.shape[0] == self.num_envs
            ):
                out[key] = value[env_idx]
            elif isinstance(value, list) and len(value) == self.num_envs:
                out[key] = value[env_idx]
            else:
                out[key] = value
        return out

    def _advance_episode_id(self, env_idx: int) -> None:
        self._episode_ids[env_idx] = self._next_episode_id
        self._next_episode_id += 1

    def process_action(self, action):
        """Process action with normalization if needed."""
        if not self.actor.normalize_actions:
            return action if isinstance(action, np.ndarray) else action.numpy()

        action_tensor = torch.tensor(action, dtype=torch.float32) if not torch.is_tensor(action) else action
        normalized_action = self.actor.normalize_action(action_tensor)
        return normalized_action.numpy()

    def get_initial_actor_state(self):
        """Get initial actor state if the actor supports it."""
        if self.actor is None:
            raise ValueError("Actor is not set")

        elif hasattr(self.actor, "get_initial_state"):
            return [self.actor.get_initial_state() for _ in range(self.num_envs)]
        else:
            return None

    def reset_actor_state_for_env(self, env_idx: int):
        """Reset actor state for a specific environment."""
        if self.actor_state is None or not hasattr(self.actor, "get_initial_state"):
            return

        if isinstance(self.actor_state, list):
            self.actor_state[env_idx] = self.actor.get_initial_state()


class EpisodeTracker:
    """Episode tracking and metrics calculation."""

    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.reset()
        self.total_steps = 0
        # Counts real underlying MuJoCo env steps. Under per-chunk semantics
        # (DiscreteCardinalActionWrapper) one outer step executes up to
        # replan_steps MuJoCo steps, and info["chunk_len_executed"] carries the
        # exact number. Falls back to total_steps when the field is absent.
        self.total_env_steps = 0
        self.episodes_collected = [0] * self.num_envs

    def reset(self):
        """Reset all tracking state."""
        self.current_rewards = [0.0] * self.num_envs
        self.current_successes = [False] * self.num_envs
        self.completed_rewards = []
        self.completed_successes = []

        # Discrete-action histogram over a sliding window (populated when info
        # carries "discrete_action"). Kept in a bounded deque so wandb sees
        # a recent-actions distribution instead of the cumulative one.
        from collections import deque
        self._recent_actions = deque(maxlen=1000)

    def add_step(self, env_idx: int, reward: float, info: Dict, done: bool, truncated: bool):
        """Add one outer decision for the given environment (total_steps += 1)."""
        self.total_steps += 1
        # Real MuJoCo env-step count via the discrete wrapper's chunk_len_executed.
        chunk_len = None
        if info is not None:
            chunk_len = info.get("chunk_len_executed", None)
            if isinstance(chunk_len, (list, np.ndarray)):
                try:
                    chunk_len = chunk_len[env_idx]
                except (IndexError, TypeError):
                    chunk_len = None
        if chunk_len is not None:
            try:
                self.total_env_steps += int(chunk_len)
            except (TypeError, ValueError):
                self.total_env_steps += 1
        else:
            self.total_env_steps += 1
        self.current_rewards[env_idx] += reward

        # Check for success indicators on both done and truncated steps
        if (done or truncated) and self.is_success(info):
            self.current_successes[env_idx] = True

        if info is not None and info.get("discrete_action") is not None:
            da = info["discrete_action"]
            if isinstance(da, (list, np.ndarray)):
                da = da[env_idx]
            # Vector-action actors (particle tilting, explicit-noise evaluation)
            # execute a raw z vector, so the wrapper reports
            # discrete_action=None (no bank index). Skip the recent-action
            # histogram for those steps rather than int(None).
            if da is not None:
                self._recent_actions.append(int(da))

    def end_episode(self, env_idx: int):
        """End an episode for the given environment."""
        self.completed_rewards.append(self.current_rewards[env_idx])
        self.completed_successes.append(self.current_successes[env_idx])

        # Reset for next episode
        self.current_rewards[env_idx] = 0.0
        self.current_successes[env_idx] = False
        self.episodes_collected[env_idx] += 1

    def get_metrics(self) -> Dict[str, float]:
        """Get episode metrics."""
        if not self.completed_rewards:
            return {
                "avg_reward": 0.0,
                "min_reward": 0.0,
                "max_reward": 0.0,
                "success_rate": 0.0,
                "num_episodes": 0,
                "total_steps": self.total_steps,
                "total_env_steps": self.total_env_steps,
            }

        metrics = {
            "ep_avg_reward": np.mean(self.completed_rewards[-self.num_envs :]),
            "ep_min_reward": np.min(self.completed_rewards[-self.num_envs :]),
            "ep_max_reward": np.max(self.completed_rewards[-self.num_envs :]),
            "success_rate": np.mean(self.completed_successes[-self.num_envs :]),
            "ep_overall_success_rate": np.mean(self.completed_successes),
            "ep_overall_reward": np.mean(self.completed_rewards),
            "num_episodes": len(self.completed_rewards),
            "total_steps": self.total_steps,
            "total_env_steps": self.total_env_steps,
        }

        # Report a histogram + entropy over the sliding window of recent actions.
        # ``get_metrics`` is called every rollout iter (often a single step), so we
        # must not reset here — otherwise we'd only ever see a 1-hot distribution.
        if self._recent_actions:
            arr = np.asarray(self._recent_actions, dtype=np.int64)
            max_idx = int(arr.max()) + 1
            counts = np.bincount(arr, minlength=max_idx).astype(np.float64)
            probs = counts / counts.sum()
            for i, p in enumerate(probs):
                metrics[f"action_hist/{i}"] = float(p)
            nonzero = probs[probs > 0]
            metrics["action_entropy"] = float(-(nonzero * np.log(nonzero)).sum())
            metrics["action_window_size"] = int(arr.size)

        return metrics

    def is_success(self, info: Dict) -> bool:
        """Check if the episode was successful based on info."""
        return info.get("is_success", False) or info.get("success", False)
