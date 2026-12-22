"""
LIBERO environment wrappers for pi0 / pi0.5.

``LiberoPI0Wrapper`` converts raw LIBERO observations to the pi0 input format
and maps LIBERO's sparse {0, 1} reward to {-1, 0}. ``VectorLiberoPromptWrapper``
adds the task prompt and a fixed 384-d zero ``language`` vector to every
observation of a vectorized LIBERO env.
"""

import gymnasium as gym
import gymnasium.vector as gym_vector
import numpy as np
from typing import Dict, Any

import sys, os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "LIBERO"))
from libero.libero.envs import OffScreenRenderEnv  # noqa: F401  (fail early if LIBERO is missing)
from anchorq.utils.pi0_integration import preprocess_obs_for_pi0

# Width of the (all-zero) ``language`` observation vector.
LANGUAGE_EMBEDDING_DIM = 384


class LiberoPI0Wrapper(gym.Wrapper):
    """
    Wrapper for LIBERO environments to work with Pi0.

    - Converts LIBERO observations to Pi0 format
    - Handles image preprocessing (resizing, flipping)
    - Manages state vector extraction
    - Shifts the sparse reward to {-1, 0} and reports success = done
    """

    def __init__(
        self,
        env,
    ):
        """
        Initialize LIBERO wrapper.

        Args:
            env: Base LIBERO environment
        """
        super().__init__(env)

        # Define observation space (Pi0 format)
        self.observation_space = gym.spaces.Dict(
            {
                "observation/state": gym.spaces.Box(low=-1, high=1, shape=(8,), dtype=np.float32),
                "observation/image": gym.spaces.Box(low=0, high=255, shape=(224, 224, 3), dtype=np.uint8),
                "observation/wrist_image": gym.spaces.Box(low=0, high=255, shape=(224, 224, 3), dtype=np.uint8),
            }
        )

        # Action space remains the same
        if not hasattr(self.env, "action_space"):
            self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)

        # Task metadata (set during reset)
        self.task_id = None
        self.task_suite = None
        self.language_instruction = None

        print("✓ LIBERO Pi0 Wrapper initialized")

        self.dsrl_key_mapping = {
            "image": ["observation/image"],
            "state": "observation/state",
            "language": "language",
        }

    def reset(self, **kwargs):
        """Reset environment and return Pi0-format observation"""
        # Reset base environment
        raw_obs, _ = self.env.reset()

        # Get language instruction
        self.language_instruction = self.env.language_instruction

        # Convert to Pi0 format
        obs = preprocess_obs_for_pi0(raw_obs)
        obs["prompt"] = self.language_instruction

        return obs, _

    def step(self, action: np.ndarray):
        """
        Execute action and return Pi0-format observation.

        Args:
            action: np.ndarray of shape (7,) - robot action

        Returns:
            obs: Pi0-format observation
            reward: Sparse reward shifted to {-1, 0}
            done: Terminal flag
            truncated: Truncation flag
            info: Info dictionary
        """
        # Execute action
        raw_obs, reward, done, truncated, info = self.env.step(action)

        # Convert observation to Pi0 format
        obs = preprocess_obs_for_pi0(raw_obs)
        obs["prompt"] = self.language_instruction

        info["language_instruction"] = self.language_instruction
        info["sparse_reward"] = reward

        # In LIBERO, done is only True when task succeeds, so success = done
        # But don't overwrite if already present in info
        if "success" not in info:
            info["success"] = done
        if done:
            assert reward == 1.0, "Reward should be 1.0 when task succeeds"

        reward -= 1  # reward is -1, 0

        return obs, np.float64(reward), done, truncated, info

    def close(self):
        """Close environment"""
        self.env.close()


class VectorLiberoPromptWrapper(gym_vector.VectorWrapper):
    """
    Adds 'prompt' (language instruction) to each observation in a vectorized LIBERO env,
    using env.language_instruction from one of the underlying environments.
    'prompt' is included in each observation dict returned by the vector env.

    Every observation also carries a fixed all-zero ``language`` vector of
    ``LANGUAGE_EMBEDDING_DIM`` floats, so the observation layout is the same one
    the paper runs used. The training configs drop ``prompt`` and ``language``
    before observations reach the replay buffer.
    """

    def __init__(self, env: gym_vector.VectorEnv):
        # Always set on the wrapper itself so __getattr__ never forwards it to the base env
        self.language_encoding: np.ndarray = np.zeros((LANGUAGE_EMBEDDING_DIM,), dtype=np.float32)

        super().__init__(env)
        self.language_instruction = None
        # SyncVectorEnv exposes envs directly. AsyncVectorEnv can only be
        # queried after its workers have reset, so reset() refreshes this.
        if hasattr(env, "envs") and env.envs:
            self.language_instruction = env.envs[0].language_instruction

        # Update observation space to include 'prompt'
        if hasattr(self, "single_observation_space"):
            orig_space = self.single_observation_space
        else:
            orig_space = self.observation_space

        # Defensive: only update if it's a Dict space and doesn't already have 'prompt'
        if isinstance(orig_space, gym.spaces.Dict) and "prompt" not in orig_space.spaces:
            # Guess dtype and shape: a language prompt is a string, so we use gym.spaces.Text if available, else ignore in obs space
            try:
                # gymnasium >=0.29 has spaces.Text
                prompt_space = gym.spaces.Text(min_length=1, max_length=512)
                spaces_dict = dict(orig_space.spaces)
                spaces_dict["prompt"] = prompt_space
                spaces_dict["language"] = gym.spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=self.language_encoding.shape,
                    dtype=np.float32,
                )
                new_space = gym.spaces.Dict(spaces_dict)
                self.single_observation_space = new_space
                self.observation_space = gym_vector.utils.batch_space(
                    new_space, self.num_envs
                )
            except Exception:
                # If gym.spaces.Text is not available, just ignore in space (will still insert into dict at runtime)
                pass

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._refresh_language_instruction()
        obs = self._add_prompt(obs)
        try:
            n = self.env.num_envs
        except Exception:
            n = len(obs) if hasattr(obs, "__len__") else 1
        obs = self._add_language_to_obs(obs, n)
        # Attach to info too, if desired
        if isinstance(info, dict):
            info = {k: dict(v, prompt=self.language_instruction) if isinstance(v, dict) else v for k, v in info.items()}
        return obs, info

    def _refresh_language_instruction(self):
        """Read the common task prompt from sync or subprocess workers."""
        try:
            if hasattr(self.env, "envs") and self.env.envs:
                value = getattr(self.env.envs[0], "language_instruction", None)
            elif hasattr(self.env, "call"):
                values = self.env.call("language_instruction")
                value = values[0] if values else None
            else:
                value = getattr(self.env, "language_instruction", None)
        except (AttributeError, IndexError):
            value = None
        if value is not None:
            self.language_instruction = value

    def step(self, actions):
        obs, reward, terminated, truncated, info = self.env.step(actions)
        obs = self._add_prompt(obs)
        try:
            n = self.env.num_envs
        except Exception:
            n = len(obs) if hasattr(obs, "__len__") else 1
        obs = self._add_language_to_obs(obs, n)
        # Attach to info for each env
        if isinstance(info, dict):
            info = {k: dict(v, prompt=self.language_instruction) if isinstance(v, dict) else v for k, v in info.items()}
        elif isinstance(info, list):
            info = [dict(i, prompt=self.language_instruction) if isinstance(i, dict) else i for i in info]
        return obs, reward, terminated, truncated, info

    def _add_prompt(self, obs: Dict[str, Any]):
        out = dict(obs)
        out["prompt"] = [self.language_instruction] * self.env.num_envs
        return out

    def __getattr__(self, name):
        """Forward unknown attributes/methods to wrapped environment."""
        return getattr(self.env, name)

    def _add_language_to_obs(self, obs, n):
        # Adds the fixed language vector under key 'language' for each env
        if isinstance(obs, dict):
            obs = dict(obs)
            # Create numpy array with shape (n, embedding_dim) instead of list
            obs["language"] = np.tile(self.language_encoding, (n, 1))  # (n, 384)
            return obs
        elif isinstance(obs, (list, tuple)):
            # for list/tuple of dicts
            for i in range(n):
                if isinstance(obs[i], dict):
                    obs[i] = dict(obs[i])
                    obs[i]["language"] = self.language_encoding  # (384,)
            return obs
        else:
            return obs  # in case of unknown obs format
