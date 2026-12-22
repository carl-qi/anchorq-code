from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import yaml

from robotwin_benchmark.config import InstructionConfig
from robotwin_benchmark.env_adapter import (
    RoboTwinEnvironment,
    RoboTwinRuntimeError,
    _RoboTwinWorkerDirectory,
)
from robotwin_benchmark.types import CAMERA_NAMES


def _write_runtime_config(root: Path) -> None:
    task_config = root / "task_config"
    embodiment = root / "assets" / "embodiments" / "aloha-agilex"
    task_config.mkdir(parents=True)
    embodiment.mkdir(parents=True)
    (task_config / "demo_clean.yml").write_text(
        yaml.safe_dump(
            {
                "embodiment": ["aloha-agilex"],
                "camera": {
                    "head_camera_type": "D435",
                    "wrist_camera_type": "D435",
                },
                "domain_randomization": {},
                "data_type": {"rgb": True, "qpos": True},
            }
        ),
        encoding="utf-8",
    )
    (task_config / "_embodiment_config.yml").write_text(
        yaml.safe_dump({"aloha-agilex": {"file_path": "./assets/embodiments/aloha-agilex"}}),
        encoding="utf-8",
    )
    (task_config / "_camera_config.yml").write_text(
        yaml.safe_dump({"D435": {"h": 2, "w": 3}}),
        encoding="utf-8",
    )
    (embodiment / "config.yml").write_text(
        yaml.safe_dump({"arm_joints_name": [["a"], ["b"]]}),
        encoding="utf-8",
    )


class FakeTask:
    instances: ClassVar[list[FakeTask]] = []

    def __init__(self):
        self.plan_success = True
        self.eval_success = False
        self.take_action_cnt = 0
        self.info_initialized = False
        self.closed_with: list[bool] = []
        self.instruction = None
        self.__class__.instances.append(self)

    def setup_demo(self, **kwargs):
        self.step_lim = 4
        self.setup_kwargs = kwargs

    def get_info(self):
        self.info_initialized = True
        return {"{A}": "object"}

    def set_instruction(self, instruction):
        self.instruction = instruction

    def get_obs(self):
        images = {name: {"rgb": np.zeros((2, 3, 3), dtype=np.uint8)} for name in CAMERA_NAMES}
        return {
            "observation": images,
            "joint_action": {"vector": np.zeros(14, dtype=np.float32)},
        }

    def take_action(self, action):
        assert self.info_initialized
        assert action.shape == (14,)
        self.take_action_cnt += 1
        self.eval_success = self.take_action_cnt == 2

    def check_success(self):
        if not self.info_initialized:
            raise AttributeError("success state has not been initialized")
        return self.eval_success

    def play_once(self):
        self.info_initialized = True
        self.eval_success = True
        return {"info": {"{A}": "object"}}

    def close_env(self, clear_cache=False):
        self.closed_with.append(clear_cache)


class InitiallySuccessfulTask(FakeTask):
    def __init__(self):
        super().__init__()
        self.eval_success = True


class InfoMustNotRunTask(FakeTask):
    def get_info(self):
        raise AssertionError("get_info must not run")

    def check_success(self):
        return self.eval_success

    def take_action(self, action):
        assert action.shape == (14,)
        self.take_action_cnt += 1
        self.eval_success = self.take_action_cnt == 2


class MutatingInitializerTask(FakeTask):
    def get_info(self):
        self.take_action_cnt += 1
        return super().get_info()


class NeverSuccessfulTask(FakeTask):
    def take_action(self, action):
        assert self.info_initialized
        assert action.shape == (14,)
        self.take_action_cnt += 1

    def check_success(self):
        if not self.info_initialized:
            raise AttributeError("success state has not been initialized")
        return False


def test_task_name_reset_initializes_success_state(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _write_runtime_config(tmp_path)
    monkeypatch.setattr(
        "robotwin_benchmark.env_adapter.load_task_class",
        lambda _root, _task: FakeTask,
    )
    environment = RoboTwinEnvironment(
        robotwin_root=tmp_path,
        task_name="fake_task",
        task_config="demo_clean",
        step_limit=4,
        instructions=InstructionConfig(
            mode="task_name",
            instruction_type="seen",
            max_descriptions=1,
        ),
    )

    observation = environment.reset(seed=7, episode_index=3)
    assert observation.instruction == "fake task"
    assert environment._task.info_initialized

    first = environment.step(np.zeros(14, dtype=np.float32))
    second = environment.step(np.zeros(14, dtype=np.float32))
    assert first.simulator_steps == 1
    assert not first.success
    assert second.success
    environment.close(clear_cache=True)
    closed_task = FakeTask.instances[-1]
    environment.close(clear_cache=False)
    assert closed_task.closed_with == [True]
    assert environment._task is None


def test_expert_seed_validation_records_episode_info(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _write_runtime_config(tmp_path)
    monkeypatch.setattr(
        "robotwin_benchmark.env_adapter.load_task_class",
        lambda _root, _task: FakeTask,
    )
    environment = RoboTwinEnvironment(
        robotwin_root=tmp_path,
        task_name="fake_task",
        task_config="demo_clean",
        step_limit=4,
        instructions=InstructionConfig(
            mode="task_name",
            instruction_type="seen",
            max_descriptions=1,
        ),
    )

    validation = environment.validate_seed(seed=9, episode_index=0)
    assert validation.expert_success
    assert validation.episode_info == {"{A}": "object"}
    assert FakeTask.instances[-1].closed_with == [True]


def test_task_name_reset_does_not_call_unneeded_get_info(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _write_runtime_config(tmp_path)
    monkeypatch.setattr(
        "robotwin_benchmark.env_adapter.load_task_class",
        lambda _root, _task: InfoMustNotRunTask,
    )
    environment = RoboTwinEnvironment(
        robotwin_root=tmp_path,
        task_name="fake_task",
        task_config="demo_clean",
        step_limit=4,
        instructions=InstructionConfig(
            mode="task_name",
            instruction_type="seen",
            max_descriptions=1,
        ),
    )

    observation = environment.reset(seed=7, episode_index=3)
    assert observation.instruction == "fake task"
    assert environment.step(np.zeros(14, dtype=np.float32)).simulator_steps == 1
    environment.close(clear_cache=True)


def test_official_reset_uses_validated_episode_info(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _write_runtime_config(tmp_path)
    monkeypatch.setattr(
        "robotwin_benchmark.env_adapter.load_task_class",
        lambda _root, _task: InfoMustNotRunTask,
    )

    def generator(_task, infos, **_kwargs):
        return [{"seen": [f"use {infos[0]['{A}']}"]}]

    monkeypatch.setattr(
        "robotwin_benchmark.env_adapter.importlib.import_module",
        lambda _name: SimpleNamespace(generate_episode_descriptions=generator),
    )
    environment = RoboTwinEnvironment(
        robotwin_root=tmp_path,
        task_name="fake_task",
        task_config="demo_clean",
        step_limit=4,
        instructions=InstructionConfig(
            mode="official",
            instruction_type="seen",
            max_descriptions=1,
        ),
    )

    observation = environment.reset(
        seed=7,
        episode_index=3,
        episode_info={"{A}": "validated object"},
    )
    assert observation.instruction == "use validated object"
    environment.close(clear_cache=True)


def test_success_initializer_cannot_advance_simulator(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _write_runtime_config(tmp_path)
    monkeypatch.setattr(
        "robotwin_benchmark.env_adapter.load_task_class",
        lambda _root, _task: MutatingInitializerTask,
    )
    environment = RoboTwinEnvironment(
        robotwin_root=tmp_path,
        task_name="fake_task",
        task_config="demo_clean",
        step_limit=4,
        instructions=InstructionConfig(
            mode="task_name",
            instruction_type="seen",
            max_descriptions=1,
        ),
    )

    with pytest.raises(RoboTwinRuntimeError, match="advanced the simulator"):
        environment.reset(seed=7, episode_index=3)
    environment.close(clear_cache=True)


def test_model_card_horizon_stops_at_native_noop_boundary(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _write_runtime_config(tmp_path)
    monkeypatch.setattr(
        "robotwin_benchmark.env_adapter.load_task_class",
        lambda _root, _task: NeverSuccessfulTask,
    )
    environment = RoboTwinEnvironment(
        robotwin_root=tmp_path,
        task_name="fake_task",
        task_config="demo_clean",
        step_limit=10,
        native_step_limit=4,
        robotwin_eval_mode=False,
        instructions=InstructionConfig(
            mode="task_name",
            instruction_type="seen",
            max_descriptions=1,
        ),
    )

    environment.reset(seed=7, episode_index=0)
    transitions = [environment.step(np.zeros(14, dtype=np.float32)) for _ in range(4)]

    assert not any(transition.truncated for transition in transitions[:3])
    assert transitions[-1].truncated
    assert transitions[-1].simulator_steps == 4
    assert environment.step_limit == 10
    assert not environment._task.setup_kwargs["eval_mode"]
    environment.close(clear_cache=True)


def test_model_card_uses_full_outer_horizon_without_internal_limit(
    monkeypatch,
    tmp_path: Path,
) -> None:
    class NoInternalLimitTask(NeverSuccessfulTask):
        def setup_demo(self, **kwargs):
            super().setup_demo(**kwargs)
            self.step_lim = None

    _write_runtime_config(tmp_path)
    monkeypatch.setattr(
        "robotwin_benchmark.env_adapter.load_task_class",
        lambda _root, _task: NoInternalLimitTask,
    )
    environment = RoboTwinEnvironment(
        robotwin_root=tmp_path,
        task_name="fake_task",
        task_config="demo_clean",
        step_limit=10,
        native_step_limit=4,
        robotwin_eval_mode=False,
        instructions=InstructionConfig(
            mode="task_name",
            instruction_type="seen",
            max_descriptions=1,
        ),
    )

    environment.reset(seed=7, episode_index=0)
    transitions = [
        environment.step(np.zeros(14, dtype=np.float32)) for _ in range(10)
    ]

    assert not any(transition.truncated for transition in transitions[:9])
    assert transitions[-1].truncated
    assert transitions[-1].simulator_steps == 10
    assert not environment._task.setup_kwargs["eval_mode"]
    environment.close(clear_cache=True)


def test_initially_successful_seed_is_rejected(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _write_runtime_config(tmp_path)
    monkeypatch.setattr(
        "robotwin_benchmark.env_adapter.load_task_class",
        lambda _root, _task: InitiallySuccessfulTask,
    )
    environment = RoboTwinEnvironment(
        robotwin_root=tmp_path,
        task_name="fake_task",
        task_config="demo_clean",
        step_limit=4,
        instructions=InstructionConfig(
            mode="task_name",
            instruction_type="seen",
            max_descriptions=1,
        ),
    )

    with pytest.raises(RoboTwinRuntimeError, match="already satisfies"):
        environment.reset(seed=4, episode_index=0)
    environment.close(clear_cache=True)

    validation = environment.validate_seed(seed=5, episode_index=0)
    assert not validation.expert_success
    assert validation.episode_info is None
    assert "already satisfies" in validation.error
    assert InitiallySuccessfulTask.instances[-1].closed_with == [True]


def test_vector_worker_directory_is_scoped(monkeypatch, tmp_path: Path) -> None:
    caller = tmp_path / "caller"
    robotwin_root = tmp_path / "robotwin"
    caller.mkdir()
    robotwin_root.mkdir()
    monkeypatch.chdir(caller)

    class RawVectorEnvironment:
        num_envs = 2

        def reset(self, **kwargs):
            self.reset_directory = Path.cwd()
            return kwargs

    raw = RawVectorEnvironment()
    wrapped = _RoboTwinWorkerDirectory(raw, robotwin_root)

    assert wrapped.reset(seed=[1, 2]) == {"seed": [1, 2]}
    assert raw.reset_directory == robotwin_root
    assert Path.cwd() == caller
    assert wrapped.num_envs == 2
