"""LIBERO environment construction shared by AnchorQ and DSRL.

``setup_libero_env`` builds the vectorized LIBERO environment used by both
training entry points:

* AnchorQ (``scripts/train.py``, FRS Candidate-Q) enables
  ``use_discrete_actions`` + ``frs_candidate_bank`` so every observation carries
  the FRS candidate bank (``envs/discrete_action_wrapper.py``);
* DSRL (``scripts/train_dsrl.py``) keeps the continuous 7-D action space and
  steers pi0 through its noise from the rollout worker.

``DummyDSRLEnv`` describes the DSRL actor's observation space (optionally with
pi0 VLM features) and its noise action space.
"""

from anchorq.envs.libero_pi0_wrapper import LiberoPI0Wrapper, VectorLiberoPromptWrapper
import copy
from typing import List, Optional, Any
import numpy as np
import gymnasium as gym
import sys
import os
from anchorq.utils.env_utils import GymToGymnasiumWrapper
from transformers import AutoModel, AutoImageProcessor
from loguru import logger
from anchorq.envs.dino_wrapper import DinoEmbeddingWrapper, VectorDinoEmbeddingWrapper
import torch


class _LiberoPinnedInitStateWrapper(gym.Wrapper):
    """Force LIBERO's env to always reset to a specific init state.

    LIBERO's ``OffScreenRenderEnv.reset()`` samples one of ~50 init states from
    the task's saved pool (advancing the internal RNG each call). For demo-
    matching / overfit runs we want every reset to yield the exact same scene
    that was recorded in the demo (``episode_idx``), so we call
    ``set_init_state(init_states[idx])`` immediately after each underlying
    reset and settle the sim with the FRS MWE's DUMMY_ACTION for a few steps.
    """

    _DUMMY_ACTION = np.array([0.0] * 6 + [-1.0], dtype=np.float32)

    def __init__(self, env: gym.Env, init_state: np.ndarray, num_steps_wait: int = 10):
        super().__init__(env)
        self._init_state = np.asarray(init_state)
        self._num_steps_wait = int(num_steps_wait)

    # LiberoPI0Wrapper (outer) reads self.env.language_instruction during
    # every reset; gym.Wrapper.__getattr__ works for missing attrs, but this
    # attribute IS set (to None) on the outer wrapper, so we need an explicit
    # forward to make sure the base env's real value bubbles up.
    @property
    def language_instruction(self):
        return self.env.language_instruction

    @language_instruction.setter
    def language_instruction(self, value):
        self.env.language_instruction = value

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # ``set_init_state`` lives on the LIBERO base env; the wrapper chain
        # forwards attribute access via __getattr__.
        set_init = getattr(self.env, "set_init_state", None)
        if set_init is not None:
            obs = set_init(self._init_state)
            for _ in range(self._num_steps_wait):
                obs, _, _, _, info = self.env.step(self._DUMMY_ACTION)
        return obs, info


def setup_libero_env(
    task_suite_name: str,
    task_id: int,
    n_envs: int,
    dinov2_model: AutoModel = None,
    dinov2_processor: AutoImageProcessor = None,
    device: torch.device = None,
    seed: int = None,
    max_episode_steps: int = 400,
    image_keys: List[str] = ["observation/image"],
    extra_keys_to_drop: List[str] = [],
    use_discrete_actions: bool = False,
    discrete_step_scale: float = 0.5,
    coarse_action_space: str = "cardinal",
    discrete_small_step_ratio: float = 0.5,
    discrete_rotation_step_scale: Optional[float] = None,
    override_gripper: bool = True,
    include_pi0_action: bool = True,
    pi0_wrapper: Optional[Any] = None,
    pi0_replan_steps: int = 10,
    pi0_flow_steps: int = 10,
    # FRS App. C.3 / Eq. 1: 0-mean Gaussian noise scale added to the FRS-recovered
    # noise before re-denoising. 0.0 disables (default). The candidate bank
    # requires 0.0 so Q scores exactly the noise pi0 executes.
    frs_noise_sigma: float = 0.0,
    frs_candidate_bank: bool = False,
    # FRS flow-solver ("euler" default / "heun") and executed-latent shrink
    # (1.0 default = no-op). Threaded alongside pi0_flow_steps into the discrete
    # wrapper. See DiscreteCardinalActionWrapper for semantics.
    frs_solver: str = "euler",
    latent_shrink: float = 1.0,
    # Overfit / demo-matching knob: if set, every env.reset() will additionally
    # call set_init_state(init_states[pin_init_state_idx]) so the sim always
    # starts from the same scene as the recorded demo. Also runs
    # ``num_steps_wait`` DUMMY_ACTION steps to let the sim settle, mirroring
    # the FRS MWE's _reset_env_and_settle helper. None disables pinning.
    pin_init_state_idx: Optional[int] = None,
    pin_init_num_steps_wait: int = 10,
    vector_backend: str = "sync",
    action_chunk_length: Optional[int] = None,
):
    """
    Setup LIBERO environment.

    Args:
        task_suite_name: Name of LIBERO task suite
        task_id: Task ID within suite
        n_envs: Number of parallel environments
        dinov2_model: DINOv2 model for embedding wrapper
        dinov2_processor: DINOv2 processor for preprocessing images
        device: Device to load DINOv2 model on
        seed: Random seed. Env ``i`` is seeded with ``seed + i``.
        max_episode_steps: Maximum number of steps per episode
        image_keys: List of image keys for DINO embedding
        extra_keys_to_drop: Additional keys to drop from observations
        use_discrete_actions / frs_candidate_bank: AnchorQ's discrete coarse
            actions with the FRS candidate bank (both must be set together).
        vector_backend: "sync" (in-process SyncVectorEnv, used for the paper
            runs) or "subproc" (one LIBERO simulator per subprocess; pi0 and
            DINO stay batched in the parent process).
        action_chunk_length: DSRL action chunk length executed per outer
            decision by the subprocess backend.

    The observation's 'language' entry is a fixed 384-d zero vector (see
    ``VectorLiberoPromptWrapper``).

    Returns:
        env: Vectorized LIBERO environment
        remove_obs_keys: Keys to remove from observations for replay buffer
    """
    try:
        from libero.libero.envs import OffScreenRenderEnv
        from libero.libero import benchmark, get_libero_path
    except ImportError:
        logger.error("LIBERO not found. Please install LIBERO.")
        sys.exit(1)

    # Determine device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info(f"Setting up LIBERO environment: {task_suite_name}, task {task_id}")

    # Get task info
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[task_suite_name]()
    task = task_suite.get_task(task_id)

    task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

    # Optional pinned init state (overfit / demo-matching). Loaded once, reused
    # by every env in the vector so all resets land on the same scene.
    pinned_init_state = None
    if pin_init_state_idx is not None:
        init_states = task_suite.get_task_init_states(task_id)
        pinned_init_state = init_states[int(pin_init_state_idx)]
        logger.info(
            f"Pinning every env.reset() to init_states[{pin_init_state_idx}] "
            f"(shape={pinned_init_state.shape}) + {pin_init_num_steps_wait} settle steps"
        )

    vector_backend = str(vector_backend).lower()
    if vector_backend not in ("sync", "subproc"):
        raise ValueError(
            f"vector_backend must be 'sync' or 'subproc', got {vector_backend!r}"
        )

    if vector_backend == "subproc":
        if frs_candidate_bank and not use_discrete_actions:
            raise ValueError(
                "frs_candidate_bank=true requires use_discrete_actions=true."
            )
        if use_discrete_actions and not frs_candidate_bank:
            raise ValueError(
                "The subprocess discrete-action backend requires "
                "frs_candidate_bank=true."
            )
        if frs_candidate_bank and pi0_wrapper is None:
            raise ValueError(
                "The subprocess FRS candidate backend requires pi0_wrapper."
            )
        if frs_candidate_bank and override_gripper:
            raise ValueError(
                "The subprocess FRS candidate backend requires "
                "override_gripper=false."
            )
        if frs_candidate_bank and float(frs_noise_sigma) != 0.0:
            raise ValueError(
                "The subprocess FRS candidate backend requires "
                "frs_noise_sigma=0 so Q scores the exact noise pi0 executes."
            )

        from anchorq.envs.libero_vector_env import (
            ActionChunkExecutor,
            VectorFRSCandidateActionWrapper,
        )

        chunk_length = (
            int(pi0_replan_steps)
            if frs_candidate_bank
            else int(action_chunk_length or 0)
        )
        if chunk_length <= 0:
            raise ValueError(
                "vector_backend=subproc requires a positive action_chunk_length "
                "(DSRL) or frs_candidate_bank=true (Candidate-Q)."
            )

        env_fns = []
        base_seed = int(seed or 0)
        for env_index in range(n_envs):
            # Bind every setup value as a default argument. In particular this
            # closure does not capture pi0 or DINO, so workers never deserialize
            # a GPU model.
            def make_subproc_env(
                task_bddl_file=task_bddl_file,
                env_seed=base_seed + env_index,
                max_episode_steps=max_episode_steps,
                pinned_init_state=pinned_init_state,
                pin_init_num_steps_wait=pin_init_num_steps_wait,
                chunk_length=chunk_length,
                task_id=task_id,
            ):
                from libero.libero.envs import OffScreenRenderEnv

                env_args = {
                    "bddl_file_name": task_bddl_file,
                    "camera_heights": 256,
                    "camera_widths": 256,
                }
                base_env = OffScreenRenderEnv(**env_args)
                base_env.seed(env_seed)
                base_env = GymToGymnasiumWrapper(
                    base_env, time_limit=max_episode_steps
                )
                if pinned_init_state is not None:
                    base_env = _LiberoPinnedInitStateWrapper(
                        base_env,
                        pinned_init_state,
                        num_steps_wait=pin_init_num_steps_wait,
                    )
                wrapped_env = LiberoPI0Wrapper(base_env)
                wrapped_env = ActionChunkExecutor(wrapped_env, chunk_length)
                wrapped_env.task_id = task_id
                return wrapped_env

            env_fns.append(make_subproc_env)

        try:
            autoreset_mode = gym.vector.AutoresetMode.DISABLED
        except AttributeError as exc:
            raise RuntimeError(
                "vector_backend=subproc requires Gymnasium >= 1.1 for disabled "
                "autoreset and reset masks."
            ) from exc
        env = gym.vector.AsyncVectorEnv(
            env_fns,
            shared_memory=True,
            context="spawn",
            daemon=True,
            autoreset_mode=autoreset_mode,
        )
        env = VectorLiberoPromptWrapper(env)
        if frs_candidate_bank:
            env = VectorFRSCandidateActionWrapper(
                env,
                pi0_wrapper=pi0_wrapper,
                replan_steps=pi0_replan_steps,
                flow_steps=pi0_flow_steps,
                step_scale=discrete_step_scale,
                coarse_action_space=coarse_action_space,
                small_step_ratio=discrete_small_step_ratio,
                rotation_step_scale=discrete_rotation_step_scale,
                include_pi0_action=include_pi0_action,
                override_gripper=override_gripper,
                frs_noise_sigma=frs_noise_sigma,
                frs_solver=frs_solver,
                latent_shrink=latent_shrink,
            )
        if dinov2_model is not None:
            env = VectorDinoEmbeddingWrapper(
                env,
                dinov2_model,
                dinov2_processor,
                device=device,
                image_keys=image_keys,
            )

        env.supports_partial_reset = True
        env.vector_backend = "subproc"
        env.dsrl_key_mapping = {
            "image": ["observation/image"],
            "state": "observation/state",
            "language": "language",
        }
        env.task_id = task_id
        env.task_suite = task_suite
        logger.info(
            f"Created {n_envs} LIBERO subprocess environments; pi0/DINO remain "
            "batched in the parent process"
        )
        remove_obs_keys = [
            "observation/wrist_image",
            "language",
            "image",
            "wrist_image",
            "prompt",
        ] + extra_keys_to_drop
        if dinov2_model:
            remove_obs_keys += image_keys
        return env, remove_obs_keys

    # Create environments
    env_fns = []
    for i in range(n_envs):

        def make_env(i=i):
            env_args = {"bddl_file_name": task_bddl_file, "camera_heights": 256, "camera_widths": 256}
            base_env = OffScreenRenderEnv(**env_args)
            base_env.seed(int(seed or 0) + i)
            base_env = GymToGymnasiumWrapper(base_env, time_limit=max_episode_steps)
            # Overfit-mode: force every reset back to the demo's init state
            # BEFORE any downstream wrapper (LiberoPI0Wrapper preprocesses obs,
            # so pinning must sit under it).
            if pinned_init_state is not None:
                base_env = _LiberoPinnedInitStateWrapper(
                    base_env, pinned_init_state, num_steps_wait=pin_init_num_steps_wait
                )
            wrapped_env = LiberoPI0Wrapper(
                base_env,
            )

            # AnchorQ: discrete coarse actions backed by the FRS candidate bank.
            # Sits inside the DINO wrapper so pi0 receives the 224x224 obs from
            # LiberoPI0Wrapper (the resolution pi0 was trained on).
            if use_discrete_actions:
                from anchorq.envs.discrete_action_wrapper import (
                    DiscreteCardinalActionWrapper,
                )

                wrapped_env = DiscreteCardinalActionWrapper(
                    wrapped_env,
                    step_scale=discrete_step_scale,
                    coarse_action_space=coarse_action_space,
                    small_step_ratio=discrete_small_step_ratio,
                    rotation_step_scale=discrete_rotation_step_scale,
                    include_pi0_action=include_pi0_action,
                    override_gripper=override_gripper,
                    pi0_wrapper=pi0_wrapper,
                    replan_steps=pi0_replan_steps,
                    flow_steps=pi0_flow_steps,
                    frs_noise_sigma=frs_noise_sigma,
                    frs_candidate_bank=frs_candidate_bank,
                    frs_solver=frs_solver,
                    latent_shrink=latent_shrink,
                )

            if dinov2_model is not None:
                # Per-env DINO wrapper: adds the DINO embedding of the camera
                # images to every observation this env returns. It sits outside
                # the discrete-action wrapper, so AnchorQ embeds one observation
                # per outer decision.
                wrapped_env = DinoEmbeddingWrapper(
                    wrapped_env, dinov2_model, dinov2_processor, device=device, image_keys=image_keys
                )

            # Set metadata
            wrapped_env.task_id = task_id
            wrapped_env.task_suite = task_suite

            return wrapped_env

        env_fns.append(make_env)

    env = gym.vector.SyncVectorEnv(env_fns)
    env = VectorLiberoPromptWrapper(env)

    logger.info(f"✓ Created {n_envs} LIBERO environments")
    remove_obs_keys = ["observation/wrist_image", "language", "image", "wrist_image", "prompt"] + extra_keys_to_drop
    if dinov2_model:
        remove_obs_keys += image_keys
    return env, remove_obs_keys


# Create dummy DSRL environment to get observation and action spaces
class DummyDSRLEnv(gym.Env):
    def __init__(
        self,
        observation_space,
        action_space,
        pi0_wrapper,
        noise_dim,
        chunk_size=None,
        action_bound=1.0,
        use_vlm_features=True,
    ):
        # Use provided observation_space and action_space to construct dsrl_observation_space

        # Take a sample obs to compute vlm_feature_dim
        example_obs = observation_space.sample()
        if "dino_embedding" in example_obs:
            example_obs.pop("dino_embedding")
        example_obs["prompt"] = "test"

        obs_space_dict = copy.deepcopy(observation_space.spaces)

        self.use_vlm_features = use_vlm_features
        if use_vlm_features:
            with torch.inference_mode():
                vlm_features = pi0_wrapper.get_features(example_obs).detach().cpu().numpy()
            vlm_feature_dim = vlm_features.shape[-1] if len(vlm_features.shape) > 1 else vlm_features.shape[0]

            obs_space_dict["vlm_features"] = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(vlm_feature_dim,), dtype=np.float32
            )

        self.observation_space = gym.spaces.Dict(obs_space_dict)
        self.action_space = gym.spaces.Box(low=-action_bound, high=action_bound, shape=(noise_dim,), dtype=float)
        if chunk_size is not None:
            self.chunk_action_space = gym.spaces.Box(
                low=-action_bound, high=action_bound, shape=(chunk_size, noise_dim), dtype=float
            )
        else:
            self.chunk_action_space = None

    def sample_action(self):
        if self.chunk_action_space is not None:
            return self.chunk_action_space.sample()[None, ...]
        else:
            return self.action_space.sample()[None, ...]

    def reset(self):
        return None, None

    def step(self, action):
        return None, 0.0, True, {}
