"""
DSRL Rollout Worker

Handles rollout collection for DSRL:
- Manages action queues (Pi0 predicts chunks)
- Queries Pi0 with noise from SAC actor
- Stores one transition per outer decision (executed action chunk) in the replay buffer
"""

from __future__ import annotations

import numpy as np
import torch
from typing import Dict, Any, TYPE_CHECKING
import gymnasium as gym
from loguru import logger
from anchorq.utils.dsrl_utils import ActionQueue, resize_images

from anchorq.rollouts.rollout_worker import RolloutWorker
from anchorq.modules.base.modeling_actor import BaseActor

if TYPE_CHECKING:
    from anchorq.envs.dsrl_env_wrappers import DummyDSRLEnv
    from anchorq.utils.pi0_integration import Pi0Wrapper


class DSRLRolloutWorker(RolloutWorker):
    def __init__(
        self,
        env: gym.Env,
        buffer,
        pi0_wrapper: Pi0Wrapper,
        action_exec_len: int,
        gamma: float = 0.99,
        actor: BaseActor = None,
        num_rollouts: int = 1,
        num_envs: int = 1,
        device: torch.device = torch.device("cpu"),
        count_by: str = "episode",  # 'step' or 'episode'
        dummy_dsrl_env: DummyDSRLEnv = None,
    ):
        super().__init__(
            env=env,
            buffer=buffer,
            actor=actor,
            num_rollouts=num_rollouts,
            num_envs=num_envs,
            device=device,
            count_by=count_by,
        )
        self.pi0 = pi0_wrapper
        self.gamma = gamma  # unused here: the buffer stores per-decision rewards
        self.action_exec_len = action_exec_len
        self.dummy_dsrl_env = dummy_dsrl_env

        # Action queues (one per environment)
        self.action_queues = ActionQueue(num_envs)

        # Track if environment needs reset
        self.needs_reset = [False] * num_envs

        # Cache for VLM features to avoid recomputation
        # dsrl_next_obs from step N becomes dsrl_obs for step N+1
        self._cached_dsrl_obs = None

        if hasattr(self.env, "envs"):
            assert hasattr(self.env.envs[0], "dsrl_key_mapping"), "env must have dsrl_key_mapping attribute"
            self.dsrl_key_mapping = self.env.envs[0].dsrl_key_mapping
        else:
            assert hasattr(self.env, "dsrl_key_mapping"), "env must have dsrl_key_mapping attribute"
            self.dsrl_key_mapping = self.env.dsrl_key_mapping

    def run(self, can_train=True) -> Dict[str, float]:
        """Main rollout loop."""
        # Reset for new rollout
        num_steps = 0
        num_episodes = 0

        while self.should_continue(num_steps, num_episodes):
            dsrl_obs, dsrl_next_obs, dsrl_actions, rewards, dones, truncateds, infos, actual_env_steps = (
                self.env_step_pi0(can_train=can_train)
            )

            # Process each environment
            for i in range(self.num_envs):
                if not self.should_collect_from_env(i):
                    continue

                # Extract data for this environment
                obs_i = self.extract_env_data(dsrl_obs, i)
                next_obs_i = self.extract_env_data(dsrl_next_obs, i)
                action_i = self.process_action(dsrl_actions[i])
                reward_i = float(rewards[i])
                done_i = bool(dones[i])
                truncated_i = bool(truncateds[i])

                # Get info safely
                info_i = self.extract_env_info(infos, i)
                actual_steps_i = self._actual_steps_for_env(actual_env_steps, i)

                # Extract success info (if episode is done/truncated)
                success_info = {}
                if done_i or truncated_i:
                    # Pass success indicators from info to buffer
                    if "is_success" in info_i:
                        success_info["is_success"] = info_i["is_success"]
                    elif "success" in info_i:
                        success_info["success"] = info_i["success"]

                # Optional per-step index reported by the env info (None if absent;
                # the LIBERO envs do not report it).
                step_in_episode = info_i.get("step_in_episode", None)
                if step_in_episode is not None:
                    # Convert to Python int if it's a numpy array/scalar
                    if isinstance(step_in_episode, np.ndarray):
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
                    **success_info,
                )

                # Update episode tracking. Bump total_steps by 1 per outer
                # DSRL decision (== one pi0 chunk of action_exec_len env steps)
                # so eval_freq / num_rollouts are counted in the same units
                # as the AnchorQ path. Stamp chunk_len_executed on info
                # so EpisodeTracker.total_env_steps still reflects real
                # MuJoCo steps (matches the FRS DiscreteCardinalActionWrapper).
                info_i["chunk_len_executed"] = actual_steps_i
                self.episode_tracker.add_step(i, reward_i, info_i, done_i, truncated_i)
                num_steps += 1

                if done_i or truncated_i:
                    # Log episode end details
                    success = info_i.get("is_success", False) or info_i.get("success", False)
                    logger.info(
                        f"Episode {self.total_episodes} ended: done={done_i}, truncated={truncated_i}, success={success}, steps={num_steps}"
                    )

                    self.episode_tracker.end_episode(i)
                    self.reset_actor_state_for_env(i)
                    # Environment is already reset in env_step_pi0, recent_obs contains reset obs
                    num_episodes += 1
                    self.total_episodes += 1
                    self._advance_episode_id(i)

        return self.episode_tracker.get_metrics()

    @staticmethod
    def _actual_steps_for_env(actual_env_steps, env_idx: int) -> int:
        values = np.asarray(actual_env_steps)
        if values.ndim == 0:
            return int(values)
        return int(values[env_idx])

    @staticmethod
    def _obs_for_pi0(obs: Dict[str, Any]) -> Dict[str, Any]:
        """Copy a vector observation and scalarize its shared task prompt."""
        pi0_obs = dict(obs)
        prompt = pi0_obs.get("prompt")
        if isinstance(prompt, np.ndarray) and prompt.ndim > 0:
            pi0_obs["prompt"] = prompt.reshape(-1)[0].item()
        elif isinstance(prompt, (list, tuple)):
            pi0_obs["prompt"] = prompt[0]
        return pi0_obs

    def _process_obs_for_dsrl(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Helper to process raw environment observation into DSRL format.
        Extracts VLM features, concatenates with proprio, and formats dict.
        """
        # Ensure prompt is present and in correct format
        if "prompt" not in obs:
            raise ValueError(f"Observation missing 'prompt' key. Available keys: {obs.keys()}")

        pi0_obs = self._obs_for_pi0(obs)

        proprio = torch.from_numpy(obs[self.dsrl_key_mapping["state"]]).to(self.device).float()

        # Prepare final DSRL observation dict
        dsrl_obs = {
            self.dsrl_key_mapping["state"]: proprio,
            "language": torch.from_numpy(obs[self.dsrl_key_mapping["language"]]).to(self.device).float(),
        }

        # Extract VLM features from Pi0
        vlm_features = None
        if self.dummy_dsrl_env.use_vlm_features:
            with torch.inference_mode():
                # do this BEFORE any image resizing below so that pi0 gets the full-res original image
                vlm_features = self.pi0.get_features(pi0_obs).to(self.device)  # (n_envs, 2048)

            # Clone to make it a normal tensor (detached from inference mode graph if any)
            dsrl_obs["vlm_features"] = vlm_features.clone()

        # use dino features
        if "dino_embedding" in obs:
            dsrl_obs["dino_embedding"] = torch.from_numpy(obs["dino_embedding"]).to(self.device).float()
        else:
            # otherwise using image features
            for img_key in self.dsrl_key_mapping["image"]:
                # resize numpy image to lower resolution 128x128
                img = resize_images(obs[img_key], 128)
                dsrl_obs[img_key] = torch.from_numpy(img).to(self.device)

        return dsrl_obs

    def env_step_pi0(self, can_train=True):
        if getattr(self.env, "vector_backend", None) == "subproc":
            return self._env_step_pi0_vector(can_train=can_train)

        # Reset environment if needed (from previous termination)
        if self.recent_obs is None or self.needs_reset[0]:
            obs, info = self.env.reset()
            self.actor_state = self.get_initial_actor_state()
            # Ensure queue is clear when resetting
            self.action_queues.clear(0)
            self.needs_reset[0] = False
            # Invalidate cache on reset
            self._cached_dsrl_obs = None
        else:
            obs = self.recent_obs

        # Reuse cached dsrl_obs if available (dsrl_next_obs from previous step)
        # This avoids recomputing Pi0 VLM features for the same observation
        if self._cached_dsrl_obs is not None:
            dsrl_obs = self._cached_dsrl_obs
        else:
            dsrl_obs = self._process_obs_for_dsrl(obs)

        # Before learning starts (can_train=False) the noise is sampled uniformly
        # from the DSRL action space instead of from the actor.
        if can_train:
            # Predict noise with actor
            noise_a, self.actor_state = self.actor.act(
                dsrl_obs.copy(), actor_state=self.actor_state, deterministic=False
            )

            dsrl_actions = noise_a.detach().cpu().numpy()
        else:
            dsrl_actions = self.dummy_dsrl_env.sample_action()

        # Query Pi0 with noise to get actions (use inference_mode). The vector
        # observation carries the task prompt as a 1-element list; pi0 needs the
        # scalar prompt string (same as get_features and the subprocess path).
        with torch.inference_mode():
            result = self.pi0.infer(
                observations=self._obs_for_pi0(obs),
                noise=dsrl_actions,
            )

        # Extract actions and add to queues
        pi0_actions = result["actions"]  # (n_envs, horizon, 7)
        if pi0_actions.ndim == 2:
            pi0_actions = np.expand_dims(pi0_actions, axis=0)

        # NOTE: the snippet below assumes there is only one environment (env_id = 0)
        env_id = 0
        action_chunk = pi0_actions[env_id, : self.action_exec_len]

        # Execute the chunk one action at a time through the vector env
        self.action_queues.add(env_id, action_chunk)

        actual_env_steps = 0
        while not self.action_queues.is_empty(0):
            single_action = self.action_queues.pop(0)[None, :]

            # Sparse reward: only last step's reward is stored (intentional)
            next_obs, rewards, dones, truncateds, infos = self.env.step(single_action)

            actual_env_steps += 1
            if dones.squeeze() or truncateds.squeeze():
                # Clear remaining actions from queue since episode ended
                self.action_queues.clear(0)
                # Mark that environment needs reset on next call
                self.needs_reset[0] = True

                break

        # Process next observation using helper
        dsrl_next_obs = self._process_obs_for_dsrl(next_obs)

        # Cache dsrl_next_obs - it becomes dsrl_obs for the next step
        # This avoids redundant Pi0 VLM feature computation
        if not (dones.squeeze() or truncateds.squeeze()):
            self._cached_dsrl_obs = dsrl_next_obs
        else:
            # Invalidate cache if episode ended (next step will use reset obs)
            self._cached_dsrl_obs = None

        # Store next_obs (which is reset obs if episode terminated, else regular next_obs)
        self.recent_obs = next_obs

        return dsrl_obs, dsrl_next_obs, dsrl_actions, rewards, dones, truncateds, infos, actual_env_steps

    def _env_step_pi0_vector(self, can_train=True):
        """Run one batched pi0 decision and one subprocess chunk step."""
        if self.recent_obs is None:
            obs, _ = self.env.reset()
            self.actor_state = self.get_initial_actor_state()
            for env_id in range(self.num_envs):
                self.action_queues.clear(env_id)
            self.needs_reset = [False] * self.num_envs
            self._cached_dsrl_obs = None
        else:
            obs = self.recent_obs

        if self._cached_dsrl_obs is None:
            dsrl_obs = self._process_obs_for_dsrl(obs)
        else:
            dsrl_obs = self._cached_dsrl_obs

        if can_train:
            noise_action, self.actor_state = self.actor.act(
                dsrl_obs.copy(),
                actor_state=self.actor_state,
                deterministic=False,
            )
            dsrl_actions = noise_action.detach().cpu().numpy()
        else:
            dsrl_actions = np.asarray(self.dummy_dsrl_env.sample_action())
            if dsrl_actions.shape[0] == 1 and self.num_envs > 1:
                dsrl_actions = np.repeat(dsrl_actions, self.num_envs, axis=0)

        if dsrl_actions.shape[0] != self.num_envs:
            raise ValueError(
                "DSRL actor batch does not match VecEnv: "
                f"expected {self.num_envs}, got {dsrl_actions.shape}."
            )

        with torch.inference_mode():
            result = self.pi0.infer(
                observations=self._obs_for_pi0(obs),
                noise=dsrl_actions,
            )
        pi0_actions = np.asarray(result["actions"], dtype=np.float32)
        if pi0_actions.ndim == 2:
            pi0_actions = pi0_actions[None, ...]
        if pi0_actions.shape[0] != self.num_envs:
            raise ValueError(
                "pi0 action batch does not match VecEnv: "
                f"expected {self.num_envs}, got {pi0_actions.shape}."
            )

        chunks = pi0_actions[:, : self.action_exec_len]
        if chunks.shape[1] != self.action_exec_len:
            raise ValueError(
                f"pi0 returned only {chunks.shape[1]} actions, but "
                f"action_exec_len={self.action_exec_len}."
            )
        next_obs, rewards, dones, truncateds, infos = self.env.step(chunks)
        actual_env_steps = np.asarray(
            [
                self.extract_env_info(infos, env_id).get(
                    "chunk_len_executed", self.action_exec_len
                )
                for env_id in range(self.num_envs)
            ],
            dtype=np.int64,
        )

        # Build replay next observations from terminal states before resetting.
        dsrl_next_obs = self._process_obs_for_dsrl(next_obs)
        reset_mask = np.logical_or(dones, truncateds).astype(np.bool_)
        if np.any(reset_mask):
            reset_obs, _ = self.env.reset(options={"reset_mask": reset_mask})
            self.recent_obs = reset_obs
            self._cached_dsrl_obs = self._process_obs_for_dsrl(reset_obs)
            for env_id in np.flatnonzero(reset_mask):
                self.action_queues.clear(int(env_id))
                self.needs_reset[int(env_id)] = False
        else:
            self.recent_obs = next_obs
            self._cached_dsrl_obs = dsrl_next_obs

        return (
            dsrl_obs,
            dsrl_next_obs,
            dsrl_actions,
            rewards,
            dones,
            truncateds,
            infos,
            actual_env_steps,
        )

    def force_reset(self):
        """
        Force reset the rollout worker state.

        SerialRunner calls this after evaluation when eval_env is the same as the
        training env, to ensure the rollout worker starts fresh with a new episode.
        """
        logger.info("[DSRLRolloutWorker] Forcing reset after evaluation...")

        # Clear action queues
        for env_id in range(self.num_envs):
            self.action_queues.clear(env_id)

        # Mark all environments as needing reset
        self.needs_reset = [True] * self.num_envs

        # Clear recent observation (will be populated on next run)
        self.recent_obs = None

        # Invalidate VLM feature cache
        self._cached_dsrl_obs = None

        # Reset actor state
        self.actor_state = self.get_initial_actor_state()

        logger.info("[DSRLRolloutWorker] State reset complete. Next run will start fresh.")
