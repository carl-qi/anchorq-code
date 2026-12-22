"""Environment construction helpers.

Only LIBERO environments (``env_name`` of the form ``"<libero_suite>/<task_id>"``)
are supported. Both the training and the evaluation environment are built by
``anchorq.envs.dsrl_env_wrappers.setup_libero_env``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

import gymnasium as gym

if TYPE_CHECKING:  # annotations only
    from transformers import AutoImageProcessor, AutoModel


def _make_env(
    env_name: str,
    num_envs: int = 4,
    max_episode_steps: int = 400,
    dinov2_model: Optional[AutoModel] = None,
    dinov2_processor: Optional[AutoImageProcessor] = None,
    device: Optional[str] = None,
    dino_image_keys: Optional[List[str]] = None,
    seed: Optional[int] = None,
    use_discrete_actions: bool = False,
    discrete_step_scale: float = 0.5,
    coarse_action_space: str = "cardinal",
    discrete_small_step_ratio: float = 0.5,
    discrete_rotation_step_scale: Optional[float] = None,
    override_gripper: bool = True,
    include_pi0_action: bool = True,
    pi0_wrapper: Optional[object] = None,
    pi0_replan_steps: int = 10,
    pi0_flow_steps: int = 10,
    frs_noise_sigma: float = 0.0,
    frs_candidate_bank: bool = False,
    frs_solver: str = "euler",
    latent_shrink: float = 1.0,
    pin_init_state_idx: Optional[int] = None,
    pin_init_num_steps_wait: int = 10,
    vector_backend: str = "sync",
) -> gym.Env:
    """
    Internal helper that builds one (vectorized) LIBERO environment.

    Args:
        env_name: ``"<libero_suite>/<task_id>"``, e.g. ``"libero_90/13"``.
        num_envs: Number of parallel environments.
        max_episode_steps: Maximum number of steps per episode.
        dinov2_model: DINOv2 model for the embedding wrapper.
        dinov2_processor: DINOv2 processor for preprocessing images.
        device: Device for the DINOv2 model (default: "cuda" if available, else "cpu").
        dino_image_keys: Image keys converted to DINO embeddings
            (default: ``["observation/image"]``).
        seed: Seed for the environment. If None, a seed is drawn with
            ``random.randint(1, 100)`` on every call.
        The remaining arguments are forwarded unchanged to ``setup_libero_env``.
    Returns:
        The created environment
    """
    # Determine device
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"

    if "libero" not in env_name:
        raise ValueError(
            f"Unsupported env_name {env_name!r}: only LIBERO environments "
            "('<libero_suite>/<task_id>') are supported."
        )

    task_suite, task_id = env_name.split("/")
    task_id = int(task_id)

    from anchorq.envs.dsrl_env_wrappers import setup_libero_env
    import random
    if seed is None:
        seed = random.randint(1,100)
    env, _ = setup_libero_env(task_suite_name=task_suite,
                            task_id=task_id,
                            n_envs=num_envs,
                            dinov2_model=dinov2_model,
                            dinov2_processor=dinov2_processor,
                            device=device,
                            max_episode_steps=max_episode_steps,
                            seed=seed,
                            image_keys=dino_image_keys if dino_image_keys is not None else ["observation/image"],
                            use_discrete_actions=use_discrete_actions,
                            discrete_step_scale=discrete_step_scale,
                            coarse_action_space=coarse_action_space,
                            discrete_small_step_ratio=discrete_small_step_ratio,
                            discrete_rotation_step_scale=discrete_rotation_step_scale,
                            include_pi0_action=include_pi0_action,
                            override_gripper=override_gripper,
                            pi0_wrapper=pi0_wrapper,
                            pi0_replan_steps=pi0_replan_steps,
                            pi0_flow_steps=pi0_flow_steps,
                            frs_noise_sigma=frs_noise_sigma,
                            frs_candidate_bank=frs_candidate_bank,
                            frs_solver=frs_solver,
                            latent_shrink=latent_shrink,
                            pin_init_state_idx=pin_init_state_idx,
                            pin_init_num_steps_wait=pin_init_num_steps_wait,
                            vector_backend=vector_backend,
                            action_chunk_length=pi0_replan_steps,
                            )
    return env


def make_env(
    env_name: str,
    num_envs: int = 4,
    max_episode_steps: int = 400,
    dinov2_model: Optional[AutoModel] = None,
    dinov2_processor: Optional[AutoImageProcessor] = None,
    device: Optional[str] = None,
    dino_image_keys: Optional[List[str]] = None,
    seed: Optional[int] = None,
    use_discrete_actions: bool = False,
    discrete_step_scale: float = 0.5,
    coarse_action_space: str = "cardinal",
    discrete_small_step_ratio: float = 0.5,
    discrete_rotation_step_scale: Optional[float] = None,
    override_gripper: bool = True,
    include_pi0_action: bool = True,
    pi0_wrapper: Optional[object] = None,
    pi0_replan_steps: int = 10,
    pi0_flow_steps: int = 10,
    frs_noise_sigma: float = 0.0,
    frs_candidate_bank: bool = False,
    frs_solver: str = "euler",
    latent_shrink: float = 1.0,
    pin_init_state_idx: Optional[int] = None,
    pin_init_num_steps_wait: int = 10,
    vector_backend: str = "sync",
) -> Tuple[gym.Env, gym.Env]:
    """
    Create LIBERO training and evaluation environments.

    The training environment has ``num_envs`` parallel copies and uses
    ``vector_backend``; the evaluation environment has a single copy and always
    uses the in-process ``"sync"`` backend. Both are built from the same
    arguments (see ``_make_env``), so with ``seed=None`` each draws its own seed.

    Args:
        env_name: ``"<libero_suite>/<task_id>"``, e.g. ``"libero_90/13"``.
        num_envs: Number of parallel environments for training
        dinov2_model: DINOv2 model for embedding wrapper
        dinov2_processor: DINOv2 processor for preprocessing images
        device: Device to load DINOv2 model on (default: "cuda" if available, else "cpu")
    Returns:
        Tuple of (training_env, eval_env)
    """
    env_kwargs = dict(
        env_name=env_name,
        max_episode_steps=max_episode_steps,
        dinov2_model=dinov2_model,
        dinov2_processor=dinov2_processor,
        device=device,
        dino_image_keys=dino_image_keys,
        seed=seed,
        use_discrete_actions=use_discrete_actions,
        discrete_step_scale=discrete_step_scale,
        coarse_action_space=coarse_action_space,
        discrete_small_step_ratio=discrete_small_step_ratio,
        discrete_rotation_step_scale=discrete_rotation_step_scale,
        include_pi0_action=include_pi0_action,
        override_gripper=override_gripper,
        pi0_wrapper=pi0_wrapper,
        pi0_replan_steps=pi0_replan_steps,
        pi0_flow_steps=pi0_flow_steps,
        frs_noise_sigma=frs_noise_sigma,
        frs_candidate_bank=frs_candidate_bank,
        frs_solver=frs_solver,
        latent_shrink=latent_shrink,
        pin_init_state_idx=pin_init_state_idx,
        pin_init_num_steps_wait=pin_init_num_steps_wait,
    )
    # Create training environment (vectorized)
    train_env = _make_env(num_envs=num_envs, vector_backend=vector_backend, **env_kwargs)

    # Create evaluation environment (single copy)
    eval_env = _make_env(num_envs=1, vector_backend="sync", **env_kwargs)

    return train_env, eval_env


class GymToGymnasiumWrapper(gym.Env):
    """
    A wrapper to convert a classic Gym environment to a Gymnasium-like interface.
    It adapts `reset()` and `step()` signatures, handles info dict changes, and supports compatibility.
    """

    def __init__(self, env, time_limit: int = None):
        super().__init__()  # make sure Env is initialized
        self.env = env
        # Action space remains the same
        if hasattr(self.env, "action_space"):
            self.action_space = self.env.action_space
        if hasattr(self.env, "observation_space"):
            self.observation_space = self.env.observation_space
        self.reward_range = getattr(env, "reward_range", None)
        self.metadata = getattr(env, "metadata", {})
        self.time_limit = time_limit
        self.current_step = 0

    def reset(self, *, seed=None, options=None):
        # Reset step counter
        self.current_step = 0
        # Gym reset sometimes does not support 'seed' or 'options'
        if seed is not None:
            try:
                obs = self.env.reset(seed=seed)
            except TypeError:
                self.env.seed(seed)
                obs = self.env.reset()
        else:
            obs = self.env.reset()
        info = {}
        if isinstance(obs, tuple) and len(obs) == 2:
            obs, info = obs
        return obs, info

    def step(self, action):
        result = self.env.step(action)
        self.current_step += 1
        if len(result) == 4:
            obs, reward, done, info = result
            terminated = done
            # Gymnasium expects terminated, truncated
            if self.time_limit is not None and self.current_step >= self.time_limit:
                truncated = True
            else:
                truncated = info.get("TimeLimit.truncated", False)
            return obs, reward, terminated, truncated, info
        elif len(result) == 5:
            # Already modern API
            return result
        else:
            raise ValueError("Unexpected number of outputs from env.step")

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        # Forward other attributes/methods to original env
        return getattr(self.env, name)
