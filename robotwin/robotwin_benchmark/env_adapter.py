"""Direct adapter around RoboTwin's task API.

The generic LeRobot Gym wrapper does not implement expert-success seed
prefiltering or RoboTwin's per-task action limits. This adapter keeps those
official evaluation semantics explicit.
"""

from __future__ import annotations

import importlib
import os
import random
import sys
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .config import InstructionConfig
from .types import ACTION_DIM, CAMERA_NAMES, EnvironmentStep, RobotObservation, SeedValidation


class RoboTwinRuntimeError(RuntimeError):
    """Raised when the simulator violates the benchmark contract."""


def _torch_grad_enabled():
    try:
        import torch
    except ImportError:
        return nullcontext()
    return torch.enable_grad()


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise RoboTwinRuntimeError(f"Expected a mapping in {path}")
    return value


def _resolve_robot_path(robotwin_root: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (robotwin_root / path).resolve()


def load_setup_kwargs(
    robotwin_root: str | Path,
    task_name: str,
    task_config: str,
) -> dict[str, Any]:
    """Load the same task, embodiment, and camera settings as RoboTwin's evaluator."""
    root = Path(robotwin_root).resolve()
    config_root = root / "task_config"
    args = deepcopy(_read_yaml(config_root / f"{task_config}.yml"))
    embodiment_types = _read_yaml(config_root / "_embodiment_config.yml")

    embodiment = args.get("embodiment", ["aloha-agilex"])
    if not isinstance(embodiment, list) or len(embodiment) not in {1, 3}:
        raise RoboTwinRuntimeError(f"Unsupported embodiment config: {embodiment!r}")

    def robot_path(name: str) -> Path:
        try:
            configured = embodiment_types[name]["file_path"]
        except (KeyError, TypeError) as exc:
            raise RoboTwinRuntimeError(f"Missing embodiment definition for {name!r}") from exc
        resolved = _resolve_robot_path(root, str(configured))
        if not (resolved / "config.yml").is_file():
            raise RoboTwinRuntimeError(
                f"RoboTwin embodiment assets are missing at {resolved}. Run runtime/prepare_assets.py."
            )
        return resolved

    if len(embodiment) == 1:
        left_robot = right_robot = robot_path(str(embodiment[0]))
        args["dual_arm_embodied"] = True
    else:
        left_robot = robot_path(str(embodiment[0]))
        right_robot = robot_path(str(embodiment[1]))
        args["embodiment_dis"] = embodiment[2]
        args["dual_arm_embodied"] = False

    args["left_robot_file"] = str(left_robot)
    args["right_robot_file"] = str(right_robot)
    args["left_embodiment_config"] = _read_yaml(left_robot / "config.yml")
    args["right_embodiment_config"] = _read_yaml(right_robot / "config.yml")

    camera_config = _read_yaml(config_root / "_camera_config.yml")
    head_camera_type = args["camera"]["head_camera_type"]
    try:
        args["head_camera_h"] = int(camera_config[head_camera_type]["h"])
        args["head_camera_w"] = int(camera_config[head_camera_type]["w"])
    except (KeyError, TypeError) as exc:
        raise RoboTwinRuntimeError(f"Invalid head camera config {head_camera_type!r}") from exc

    args.update(
        collect_data=False,
        eval_mode=True,
        eval_video_log=False,
        render_freq=0,
        save_data=False,
        task_config=task_config,
        task_name=task_name,
    )
    return args


def load_task_class(robotwin_root: str | Path, task_name: str) -> type:
    root = str(Path(robotwin_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        module = importlib.import_module(f"envs.{task_name}")
    except ImportError as exc:
        raise RoboTwinRuntimeError(f"Could not import RoboTwin task {task_name!r} from {root}") from exc
    task_class = getattr(module, task_name, None)
    if task_class is None:
        raise RoboTwinRuntimeError(f"Task class {task_name!r} is absent from envs/{task_name}.py")
    return task_class


class _RoboTwinWorkerDirectory:
    """Start lazy LeRobot workers from the RoboTwin repository root."""

    def __init__(self, env: Any, root: Path):
        self._env = env
        self._root = root
        self.num_envs = env.num_envs

    def reset(self, **kwargs):
        previous = Path.cwd()
        os.chdir(self._root)
        try:
            return self._env.reset(**kwargs)
        finally:
            os.chdir(previous)

    def __getattr__(self, name: str):
        return getattr(self._env, name)


def create_lerobot_vector_environment(
    *,
    robotwin_root: str | Path,
    task_name: str,
    num_envs: int,
    step_limit: int,
):
    """Create LeRobot's native shared-memory AsyncVectorEnv for one task."""
    if num_envs <= 0:
        raise ValueError("Vector environment requires num_envs > 0")

    root = str(Path(robotwin_root).resolve())
    os.environ["ASSETS_PATH"] = root
    # LeRobot's RoboTwin wrapper resets inside step() after a terminal
    # transition. That hidden reset can raise UnStableError and kill every lane
    # in AsyncVectorEnv. Its FreezeAfterEpisodeEnd wrapper already absorbs
    # Gymnasium's later autoreset, so disable only the redundant inner reset.
    os.environ["ROBOTWIN_DISABLE_LEROBOT_AUTO_RESET"] = "1"
    # RoboTwin stops accepting actions at each task's native step limit. End
    # the Gymnasium episode there instead of running a silent no-op tail to a
    # larger protocol-wide horizon.
    os.environ["ROBOTWIN_RESPECT_NATIVE_STEP_LIMIT"] = "1"
    if root not in sys.path:
        sys.path.insert(0, root)

    try:
        import gymnasium as gym
        from lerobot.envs.robotwin import create_robotwin_envs
    except ImportError as exc:
        raise RoboTwinRuntimeError(
            "LeRobot RoboTwin vector dependencies are unavailable. "
            "Use the pinned benchmark runtime."
        ) from exc

    task_envs = create_robotwin_envs(
        task=task_name,
        n_envs=num_envs,
        env_cls=gym.vector.AsyncVectorEnv,
        camera_names=CAMERA_NAMES,
        episode_length=step_limit,
        action_mode="joint",
    )
    return _RoboTwinWorkerDirectory(task_envs[task_name][0], Path(root))


class RoboTwinEnvironment:
    """Single-task RoboTwin environment with an explicit episode lifecycle."""

    def __init__(
        self,
        *,
        robotwin_root: str | Path,
        task_name: str,
        task_config: str,
        step_limit: int,
        native_step_limit: int | None = None,
        robotwin_eval_mode: bool = True,
        instructions: InstructionConfig,
        instruction_seed_offset: int = 0,
    ):
        self.robotwin_root = Path(robotwin_root).resolve()
        os.environ["ASSETS_PATH"] = str(self.robotwin_root)
        self.task_name = task_name
        self.task_config = task_config
        self.step_limit = step_limit
        self.native_step_limit = (
            native_step_limit if native_step_limit is not None else step_limit
        )
        self.robotwin_eval_mode = robotwin_eval_mode
        self.instructions = instructions
        self.instruction_seed_offset = instruction_seed_offset
        self._task_class = load_task_class(self.robotwin_root, task_name)
        self._setup_kwargs = load_setup_kwargs(self.robotwin_root, task_name, task_config)
        self._task: Any | None = None
        self._instruction = ""
        self._outer_steps = 0
        self._runtime_noop_limit: int | None = None

    def _new_task(self) -> Any:
        return self._task_class()

    def _setup(self, task: Any, seed: int, episode_index: int) -> None:
        kwargs = deepcopy(self._setup_kwargs)
        kwargs["eval_mode"] = self.robotwin_eval_mode
        with _torch_grad_enabled():
            task.setup_demo(
                now_ep_num=episode_index,
                seed=seed,
                is_test=True,
                **kwargs,
            )
        runtime_limit = getattr(task, "step_lim", None)
        self._runtime_noop_limit = (
            int(runtime_limit) if runtime_limit is not None else None
        )
        if (
            self.robotwin_eval_mode
            and self._runtime_noop_limit != self.native_step_limit
        ):
            raise RoboTwinRuntimeError(
                f"Step-limit drift for {self.task_name}: "
                f"registry={self.native_step_limit}, "
                f"runtime={self._runtime_noop_limit}"
            )

    @staticmethod
    def _close_task(task: Any, clear_cache: bool) -> None:
        if task is None or not hasattr(task, "close_env"):
            return
        try:
            task.close_env(clear_cache=clear_cache)
        except TypeError:
            task.close_env()

    @staticmethod
    def _episode_info(task: Any) -> dict[str, Any]:
        if not hasattr(task, "get_info"):
            return {}
        info = task.get_info()
        if not isinstance(info, dict):
            raise RoboTwinRuntimeError(f"RoboTwin get_info() returned {type(info).__name__}, expected dict")
        return info

    @staticmethod
    def _successful(task: Any) -> bool:
        success = bool(getattr(task, "eval_success", False))
        return success or bool(task.check_success())

    @classmethod
    def _initial_success(cls, task: Any) -> tuple[bool, dict[str, Any] | None]:
        """Initialize broken success predicates without allowing scene motion."""
        try:
            return cls._successful(task), None
        except AttributeError as exc:
            before_steps = int(getattr(task, "take_action_cnt", 0))
            episode_info = cls._episode_info(task)
            after_steps = int(getattr(task, "take_action_cnt", 0))
            if after_steps != before_steps:
                raise RoboTwinRuntimeError(
                    "RoboTwin get_info() advanced the simulator while initializing "
                    f"the success predicate: {before_steps} -> {after_steps}"
                ) from exc
            return cls._successful(task), episode_info

    def validate_seed(self, seed: int, episode_index: int) -> SeedValidation:
        """Run RoboTwin's scripted expert once and record whether the seed is valid."""
        task = self._new_task()
        episode_info: dict[str, Any] | None = None
        try:
            self._setup(task, seed, episode_index)
            initially_successful, initializer_info = self._initial_success(task)
            episode_info = initializer_info
            if initially_successful:
                raise RoboTwinRuntimeError(
                    f"Initial state for {self.task_name}, seed {seed} already satisfies the success predicate"
                )
            with _torch_grad_enabled():
                expert_info = task.play_once()
            if isinstance(expert_info, dict) and isinstance(expert_info.get("info"), dict):
                episode_info = expert_info["info"]
            if episode_info is None:
                raise RoboTwinRuntimeError(
                    f"Expert rollout for {self.task_name}, seed {seed} did not return episode metadata"
                )
            success = bool(getattr(task, "plan_success", False)) and self._successful(task)
            return SeedValidation(
                task=self.task_name,
                seed=seed,
                episode_index=episode_index,
                expert_success=success,
                episode_info=episode_info,
            )
        except Exception as exc:
            return SeedValidation(
                task=self.task_name,
                seed=seed,
                episode_index=episode_index,
                expert_success=False,
                episode_info=episode_info,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._close_task(task, clear_cache=True)

    def _generate_instruction(self, seed: int, episode_info: dict[str, Any]) -> str:
        if self.instructions.mode == "task_name":
            return self.task_name.replace("_", " ")

        try:
            generator = importlib.import_module(
                "description.utils.generate_episode_instructions"
            ).generate_episode_descriptions
            instruction_seed = seed + self.instruction_seed_offset
            descriptions = generator(
                self.task_name,
                [episode_info],
                max_descriptions=self.instructions.max_descriptions,
                seed=instruction_seed,
            )
            options = descriptions[0][self.instructions.instruction_type]
        except Exception as exc:
            raise RoboTwinRuntimeError(
                f"Failed to generate an official instruction for {self.task_name}, seed {seed}"
            ) from exc
        if not options:
            raise RoboTwinRuntimeError(
                f"No {self.instructions.instruction_type} instructions for {self.task_name}, seed {seed}"
            )
        return str(random.Random(instruction_seed).choice(options))

    def reset(
        self,
        seed: int,
        episode_index: int,
        episode_info: dict[str, Any] | None = None,
    ) -> RobotObservation:
        self.close(clear_cache=False)
        self._task = self._new_task()
        self._outer_steps = 0
        self._runtime_noop_limit = None
        self._setup(self._task, seed, episode_index)

        initially_successful, initializer_info = self._initial_success(self._task)
        if initially_successful:
            raise RoboTwinRuntimeError(
                f"Initial state for {self.task_name}, seed {seed} already satisfies the success predicate"
            )
        if self.instructions.mode == "official":
            if episode_info is None:
                raise RoboTwinRuntimeError(
                    f"Official evaluation for {self.task_name}, seed {seed} requires validated episode metadata"
                )
            prompt_info = episode_info
        else:
            prompt_info = initializer_info or {}
        self._instruction = self._generate_instruction(seed, prompt_info)
        if hasattr(self._task, "set_instruction"):
            self._task.set_instruction(instruction=self._instruction)
        return self._observe()

    def _observe(self) -> RobotObservation:
        if self._task is None:
            raise RoboTwinRuntimeError("Environment must be reset before observation")
        raw = self._task.get_obs()
        camera_root = raw.get("observation")
        if not isinstance(camera_root, dict):
            raise RoboTwinRuntimeError("RoboTwin observation is missing its camera mapping")

        images: dict[str, np.ndarray] = {}
        for camera_name in CAMERA_NAMES:
            camera = camera_root.get(camera_name)
            image = camera.get("rgb") if isinstance(camera, dict) else None
            if image is None:
                raise RoboTwinRuntimeError(f"RoboTwin observation is missing required camera {camera_name!r}")
            array = np.asarray(image)
            if array.ndim != 3 or array.shape[-1] < 3:
                raise RoboTwinRuntimeError(f"Camera {camera_name!r} has invalid image shape {array.shape}")
            images[camera_name] = np.ascontiguousarray(array[..., :3], dtype=np.uint8)

        joint_action = raw.get("joint_action")
        state = joint_action.get("vector") if isinstance(joint_action, dict) else None
        state_array = np.asarray(state, dtype=np.float32).reshape(-1)
        if state_array.shape != (ACTION_DIM,):
            raise RoboTwinRuntimeError(f"Expected {ACTION_DIM}-D joint state, got shape {state_array.shape}")
        if not np.isfinite(state_array).all():
            raise RoboTwinRuntimeError("RoboTwin returned a non-finite joint state")

        return RobotObservation(
            images=images,
            state=np.ascontiguousarray(state_array),
            instruction=self._instruction,
        )

    def step(self, action: np.ndarray) -> EnvironmentStep:
        if self._task is None:
            raise RoboTwinRuntimeError("Environment must be reset before step")
        action_array = np.asarray(action, dtype=np.float32)
        if action_array.shape != (ACTION_DIM,):
            raise RoboTwinRuntimeError(f"Expected action shape ({ACTION_DIM},), got {action_array.shape}")
        if not np.isfinite(action_array).all():
            raise RoboTwinRuntimeError("Policy produced a non-finite action")

        with _torch_grad_enabled():
            self._task.take_action(action_array)
        self._outer_steps += 1

        success = self._successful(self._task)
        # Some tasks install their own limit even when RoboTwin eval_mode is
        # disabled. take_action() is immutable after that boundary, so skipping
        # the remaining LeRobot outer horizon preserves the success outcome.
        internal_noop_reached = (
            self._runtime_noop_limit is not None
            and self._outer_steps >= self._runtime_noop_limit
        )
        evaluation_limit_reached = self._outer_steps >= self.step_limit
        truncated = (internal_noop_reached or evaluation_limit_reached) and not success

        return EnvironmentStep(
            observation=self._observe(),
            reward=float(success),
            terminated=success,
            truncated=truncated,
            success=success,
            simulator_steps=self._outer_steps,
        )

    def close(self, clear_cache: bool = False) -> None:
        task = self._task
        self._task = None
        self._close_task(task, clear_cache=clear_cache)
