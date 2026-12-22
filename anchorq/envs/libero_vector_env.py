"""Parent/child wrappers for parallel LIBERO simulation.

The subprocesses own only MuJoCo environments. GPU-backed pi0 and DINO models
stay in the parent process, where their inputs can be batched across simulators.
"""

from __future__ import annotations

import copy
from typing import Any, Optional

import gymnasium as gym
import numpy as np

from anchorq.envs import discrete_action_wrapper as discrete


class ActionChunkExecutor(gym.Wrapper):
    """Execute a fixed-size action chunk inside one simulator process."""

    def __init__(self, env: gym.Env, chunk_length: int):
        super().__init__(env)
        self.chunk_length = int(chunk_length)
        if self.chunk_length <= 0:
            raise ValueError(f"chunk_length must be positive, got {chunk_length}")
        if not all(
            hasattr(env.action_space, attr)
            for attr in ("low", "high", "shape", "dtype")
        ):
            raise TypeError(
                "ActionChunkExecutor requires a Box action space, got "
                f"{type(env.action_space).__name__}"
            )

        low = np.broadcast_to(
            env.action_space.low, (self.chunk_length, *env.action_space.shape)
        )
        high = np.broadcast_to(
            env.action_space.high, (self.chunk_length, *env.action_space.shape)
        )
        self.action_space = gym.spaces.Box(
            low=low,
            high=high,
            dtype=env.action_space.dtype,
        )
        self.dsrl_key_mapping = getattr(env, "dsrl_key_mapping", None)

    def step(self, actions):
        actions = np.asarray(actions, dtype=self.env.action_space.dtype)
        if actions.shape != self.action_space.shape:
            raise ValueError(
                f"Expected action chunk shape {self.action_space.shape}, "
                f"got {actions.shape}"
            )

        last_obs = None
        last_reward = 0.0
        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        steps_executed = 0
        for action in actions:
            last_obs, reward, terminated, truncated, step_info = self.env.step(action)
            last_reward = float(reward)
            info = dict(step_info) if step_info is not None else {}
            steps_executed += 1
            if terminated or truncated:
                break

        # DSRLRolloutWorker and EpisodeTracker read the executed-step count from
        # this key.
        info["chunk_len_executed"] = steps_executed
        return (
            last_obs,
            np.float64(last_reward),
            bool(terminated),
            bool(truncated),
            info,
        )


class VectorFRSCandidateActionWrapper(gym.vector.VectorWrapper):
    """Batched parent-side controller for the FRS candidate-Q action space."""

    def __init__(
        self,
        env: gym.vector.VectorEnv,
        pi0_wrapper,
        replan_steps: int = 10,
        flow_steps: int = 10,
        step_scale: float = 1.0,
        coarse_action_space: str = discrete.COARSE_ACTION_SPACE_CARDINAL,
        small_step_ratio: float = 0.5,
        rotation_step_scale: Optional[float] = None,
        include_pi0_action: bool = True,
        override_gripper: bool = False,
        frs_noise_sigma: float = 0.0,
        frs_solver: str = "euler",
        latent_shrink: float = 1.0,
    ):
        super().__init__(env)
        if pi0_wrapper is None:
            raise ValueError("FRS candidate VecEnv requires pi0_wrapper.")
        if override_gripper:
            raise ValueError(
                "FRS candidate VecEnv requires override_gripper=false."
            )
        if float(frs_noise_sigma) != 0.0:
            raise ValueError(
                "FRS candidate VecEnv requires frs_noise_sigma=0 so Q scores "
                "the exact noise executed by pi0."
            )

        self._pi0 = pi0_wrapper
        self._replan_steps = int(replan_steps)
        self._flow_steps = int(flow_steps)
        self.step_scale = float(step_scale)
        self.coarse_action_space = str(coarse_action_space).lower()
        self.small_step_ratio = float(small_step_ratio)
        self.rotation_step_scale = (
            self.step_scale
            if rotation_step_scale is None
            else float(rotation_step_scale)
        )
        self.include_pi0_action = bool(include_pi0_action)
        self.override_gripper = False
        self.pi0_action_idx = 0 if self.include_pi0_action else None
        self.gripper_toggle_idx = None
        self._frs_solver = str(frs_solver)
        self._latent_shrink = float(latent_shrink)
        if self._latent_shrink <= 0.0:
            raise ValueError(
                f"latent_shrink must be positive, got {latent_shrink}"
            )

        self._steer_action_specs = discrete._build_steer_action_specs(
            self.coarse_action_space,
            self.small_step_ratio,
            include_pi0_action=self.include_pi0_action,
            override_gripper=False,
        )
        num_actions = discrete.num_discrete_actions_for(
            self.coarse_action_space,
            self.small_step_ratio,
            include_pi0_action=self.include_pi0_action,
            override_gripper=False,
        )
        self.single_action_space = gym.spaces.Discrete(num_actions)
        self.action_space = gym.vector.utils.batch_space(
            self.single_action_space, self.num_envs
        )

        horizon = getattr(self._pi0, "action_horizon", None)
        latent_dim = getattr(self._pi0.policy, "action_dim", None)
        if horizon is None or latent_dim is None:
            raise ValueError(
                "pi0_wrapper must expose action_horizon and policy.action_dim."
            )
        self._action_horizon = int(horizon)
        self._z_latent_dim = int(latent_dim)
        self._q01, self._q99 = discrete._extract_libero_action_quantiles(
            self._pi0.policy
        )

        expected_chunk_shape = (self._replan_steps, len(self._q01))
        if tuple(env.single_action_space.shape) != expected_chunk_shape:
            raise ValueError(
                "The subprocess chunk action space does not match Candidate-Q: "
                f"expected {expected_chunk_shape}, got "
                f"{env.single_action_space.shape}."
            )

        new_spaces = dict(env.single_observation_space.spaces)
        new_spaces[discrete.FRS_CANDIDATE_BANK_KEY] = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(
                num_actions,
                self._action_horizon,
                self._z_latent_dim,
            ),
            dtype=np.float16,
        )
        self.single_observation_space = gym.spaces.Dict(new_spaces)
        self.observation_space = gym.vector.utils.batch_space(
            self.single_observation_space, self.num_envs
        )

        self._frs_candidate_bank_enabled = True
        self._cached_frs_candidate_bank: Optional[np.ndarray] = None
        self._last_obs: Optional[dict[str, Any]] = None

    @property
    def last_obs(self):
        return self._last_obs

    def _reference_chunk(self, spec) -> np.ndarray:
        direction = np.zeros(3, dtype=np.float32)
        direction[spec.axis] = float(spec.sign)
        return discrete._make_reference_chunk(
            direction=direction,
            action_horizon=self._action_horizon,
            step_scale=self.step_scale,
            action_q01=self._q01,
            action_q99=self._q99,
        )

    @staticmethod
    def _scalar_prompt(value):
        if isinstance(value, np.ndarray) and value.ndim > 0:
            return value.reshape(-1)[0].item()
        if isinstance(value, (list, tuple)):
            return value[0]
        return value

    @classmethod
    def _repeat_observations(
        cls, obs: dict[str, Any], batch_size: int, repeats: int
    ) -> dict[str, Any]:
        out = {}
        for key, value in obs.items():
            if key == "prompt":
                out[key] = cls._scalar_prompt(value)
            elif (
                isinstance(value, np.ndarray)
                and value.ndim > 0
                and value.shape[0] == batch_size
            ):
                out[key] = np.repeat(value, repeats, axis=0)
            elif isinstance(value, (list, tuple)) and len(value) == batch_size:
                out[key] = [
                    item for item in value for _ in range(repeats)
                ]
            else:
                out[key] = value
        return out

    @staticmethod
    def _take_observations(
        obs: dict[str, Any], env_ids: np.ndarray, full_batch_size: int
    ) -> dict[str, Any]:
        out = {}
        for key, value in obs.items():
            if (
                isinstance(value, np.ndarray)
                and value.ndim > 0
                and value.shape[0] == full_batch_size
            ):
                out[key] = value[env_ids]
            elif isinstance(value, (list, tuple)) and len(value) == full_batch_size:
                out[key] = [value[int(i)] for i in env_ids]
            else:
                out[key] = value
        return out

    @staticmethod
    def _batch_single_observation(obs: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for key, value in obs.items():
            if key == "prompt":
                out[key] = value
            elif isinstance(value, np.ndarray):
                out[key] = value[None, ...]
            else:
                out[key] = value
        return out

    def _build_candidate_banks(
        self, obs: dict[str, Any], batch_size: int
    ) -> np.ndarray:
        steer_items = sorted(self._steer_action_specs.items())
        references = np.stack(
            [self._reference_chunk(spec) for _, spec in steer_items], axis=0
        )
        repeated_references = np.tile(references[None, ...], (batch_size, 1, 1, 1))
        flattened_references = repeated_references.reshape(
            batch_size * len(steer_items),
            self._action_horizon,
            references.shape[-1],
        )
        pi0_obs = self._repeat_observations(
            copy.deepcopy(obs), batch_size, len(steer_items)
        )

        steer_noise = self._pi0.reverse_flow(
            pi0_obs,
            flattened_references,
            num_steps=self._flow_steps,
        )
        steer_noise = np.asarray(steer_noise, dtype=np.float32)
        expected = (
            batch_size * len(steer_items),
            self._action_horizon,
            self._z_latent_dim,
        )
        if steer_noise.shape != expected:
            raise ValueError(
                "Batched reverse_flow returned an unexpected shape: "
                f"expected {expected}, got {steer_noise.shape}."
            )
        steer_noise = steer_noise.reshape(
            batch_size,
            len(steer_items),
            self._action_horizon,
            self._z_latent_dim,
        )

        banks = np.empty(
            (
                batch_size,
                self.single_action_space.n,
                self._action_horizon,
                self._z_latent_dim,
            ),
            dtype=np.float32,
        )
        filled = np.zeros(self.single_action_space.n, dtype=bool)
        for row, (idx, _) in enumerate(steer_items):
            banks[:, idx] = steer_noise[:, row]
            filled[idx] = True
        if self.pi0_action_idx is not None:
            banks[:, self.pi0_action_idx] = np.random.randn(
                batch_size,
                self._action_horizon,
                self._z_latent_dim,
            ).astype(np.float32)
            filled[self.pi0_action_idx] = True
        if not bool(filled.all()):
            raise RuntimeError(
                "Missing candidate rows "
                f"{np.flatnonzero(~filled).tolist()}."
            )
        return banks.astype(np.float16)

    def build_frs_candidate_bank_for_obs(self, obs: dict) -> np.ndarray:
        batched = self._batch_single_observation(obs)
        return self._build_candidate_banks(batched, batch_size=1)[0]

    def _augment_observation(
        self, obs: dict[str, Any], reset_mask: Optional[np.ndarray] = None
    ) -> dict[str, Any]:
        if reset_mask is None:
            env_ids = np.arange(self.num_envs)
        else:
            env_ids = np.flatnonzero(reset_mask)
        selected_obs = self._take_observations(obs, env_ids, self.num_envs)
        new_banks = self._build_candidate_banks(selected_obs, len(env_ids))
        if self._cached_frs_candidate_bank is None or reset_mask is None:
            self._cached_frs_candidate_bank = np.empty(
                (
                    self.num_envs,
                    self.single_action_space.n,
                    self._action_horizon,
                    self._z_latent_dim,
                ),
                dtype=np.float16,
            )
        self._cached_frs_candidate_bank[env_ids] = new_banks
        augmented = dict(obs)
        augmented[discrete.FRS_CANDIDATE_BANK_KEY] = (
            self._cached_frs_candidate_bank.copy()
        )
        return augmented

    def reset(self, *, seed=None, options=None):
        reset_mask = None
        if options is not None and "reset_mask" in options:
            reset_mask = np.asarray(options["reset_mask"], dtype=np.bool_).copy()
        obs, info = self.env.reset(seed=seed, options=options)
        self._last_obs = obs
        return self._augment_observation(obs, reset_mask), info

    def _decode_actions(self, actions) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._cached_frs_candidate_bank is None:
            raise RuntimeError("Call reset() before step().")
        action_array = np.asarray(actions)
        expected_noise_shape = (
            self.num_envs,
            self._action_horizon,
            self._z_latent_dim,
        )
        if action_array.shape == expected_noise_shape:
            noise = action_array.astype(np.float32)
            bank = self._cached_frs_candidate_bank.astype(np.float32)
            distances = np.linalg.norm(
                bank.reshape(self.num_envs, bank.shape[1], -1)
                - noise.reshape(self.num_envs, 1, -1),
                axis=-1,
            )
            indices = np.argmin(distances, axis=1).astype(np.int64)
            offsets = distances[np.arange(self.num_envs), indices]
            return noise, indices, offsets

        indices = action_array.reshape(self.num_envs).astype(np.int64)
        if np.any(indices < 0) or np.any(indices >= self.single_action_space.n):
            raise ValueError(
                f"Discrete actions {indices.tolist()} are outside "
                f"{self.single_action_space}."
            )
        noise = self._cached_frs_candidate_bank[
            np.arange(self.num_envs), indices
        ].astype(np.float32)
        return noise, indices, np.zeros(self.num_envs, dtype=np.float32)

    @staticmethod
    def _add_vector_info(info: dict, key: str, values) -> None:
        info[key] = np.asarray(values)
        info[f"_{key}"] = np.ones(len(values), dtype=np.bool_)

    def step(self, actions):
        noise, nearest_indices, offsets = self._decode_actions(actions)
        explicit_noise = np.asarray(actions).shape == noise.shape
        decode_noise = noise
        if self._latent_shrink != 1.0:
            decode_noise = (self._latent_shrink * decode_noise).astype(np.float32)

        pi0_obs = copy.deepcopy(self._last_obs)
        if "prompt" in pi0_obs:
            pi0_obs["prompt"] = self._scalar_prompt(pi0_obs["prompt"])
        result = self._pi0.infer(
            pi0_obs,
            noise=decode_noise,
            solver=self._frs_solver,
        )
        chunks = np.asarray(result["actions"], dtype=np.float32)
        expected_prefix = (self.num_envs, self._action_horizon)
        if chunks.ndim != 3 or chunks.shape[:2] != expected_prefix:
            raise ValueError(
                "Batched pi0 inference returned an unexpected action shape: "
                f"expected ({self.num_envs}, {self._action_horizon}, D), "
                f"got {chunks.shape}."
            )

        obs, rewards, terminated, truncated, info = self.env.step(
            chunks[:, : self._replan_steps, : len(self._q01)]
        )
        self._last_obs = obs
        augmented = self._augment_observation(obs)

        info = dict(info)
        reported_indices = (
            np.full(self.num_envs, None, dtype=object)
            if explicit_noise
            else nearest_indices
        )
        self._add_vector_info(info, "discrete_action", reported_indices)
        self._add_vector_info(
            info,
            "pi0_action_used",
            nearest_indices == self.pi0_action_idx
            if self.pi0_action_idx is not None
            else np.zeros(self.num_envs, dtype=bool),
        )
        if explicit_noise:
            self._add_vector_info(info, "executed_noise", noise)
            self._add_vector_info(info, "nearest_candidate_idx", nearest_indices)
            self._add_vector_info(info, "candidate_offset", offsets)

        return augmented, rewards, terminated, truncated, info
