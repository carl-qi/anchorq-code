from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from robotwin_benchmark.env_adapter import RoboTwinRuntimeError
from robotwin_benchmark.native_vector_env import (
    NativeVectorStep,
    RoboTwinNativeVectorEnvironment,
    _preserve_process_rng_state,
    load_native_vector_config,
    resolve_lane_simulator_steps,
)
from robotwin_benchmark.types import CAMERA_NAMES


def _write_task_config(root: Path) -> None:
    config_dir = root / "task_config"
    config_dir.mkdir(parents=True)
    (config_dir / "demo_clean.yml").write_text(
        yaml.safe_dump(
            {
                "embodiment": ["aloha-agilex"],
                "camera": {
                    "head_camera_type": "D435",
                    "wrist_camera_type": "D435",
                },
                "data_type": {"rgb": True, "qpos": True},
                "save_path": "./data",
                "collect_data": True,
                "eval_video_log": True,
            }
        ),
        encoding="utf-8",
    )


def test_native_simulator_calls_do_not_advance_learner_rngs() -> None:
    import torch

    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    expected = (random.random(), np.random.rand(), torch.rand(()).item())

    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    with _preserve_process_rng_state():
        random.seed(99)
        np.random.seed(99)
        torch.manual_seed(99)
        random.random()
        np.random.rand()
        torch.rand(())
    actual = (random.random(), np.random.rand(), torch.rand(()).item())

    assert actual == pytest.approx(expected)


def _raw_observation(lane: int) -> dict:
    return {
        "full_image": np.full((2, 3, 3), lane, dtype=np.uint8),
        "left_wrist_image": np.full((2, 3, 3), lane + 1, dtype=np.uint8),
        "right_wrist_image": np.full((2, 3, 3), lane + 2, dtype=np.uint8),
        "state": np.full(14, lane, dtype=np.float32),
        "instruction": "ignored upstream instruction",
    }


class _Executor:
    def __init__(self):
        self.shutdown_args = None

    def shutdown(self, **kwargs):
        self.shutdown_args = kwargs


class _SubEnv:
    def __init__(self, observation, args):
        self.observation = observation
        self.args = args
        self.task = SimpleNamespace(
            ep_num=-1,
            take_action_cnt=0,
            run_steps=0,
            eval_mode=bool(args["eval_mode"]),
            step_lim=int(args["step_lim"]),
        )

    def create_instruction(self):
        return "official instruction"

    def get_obs(self):
        return self.observation


class _RawVectorEnvironment:
    def __init__(self, *, n_envs: int, task_config=None):
        self.n_envs = n_envs
        self.args = task_config or {"eval_mode": False, "step_lim": 800}
        # Match the pinned upstream bug: VectorEnv overwrites the requested mode.
        self.args["eval_mode"] = True
        self.reset_calls = []
        self.closed_with = None
        self.env_thread_pool = _Executor()
        self.observations = [_raw_observation(index) for index in range(n_envs)]
        self.envs = [_SubEnv(observation, self.args) for observation in self.observations]

    def reset(self, **kwargs):
        self.reset_calls.append(kwargs)
        indices = list(kwargs.get("env_idx", range(self.n_envs)))
        seeds = kwargs.get("env_seeds")
        for offset, index in enumerate(indices):
            task = self.envs[index].task
            if seeds is not None:
                task.ep_num = int(seeds[offset])
            task.take_action_cnt = 0
            task.eval_mode = bool(self.args["eval_mode"])
            task.step_lim = int(self.args["step_lim"])

    def get_obs(self):
        return self.observations

    def step(self, actions):
        assert actions.shape == (self.n_envs, 5, 14)
        for index, sub_env in enumerate(self.envs):
            sub_env.task.take_action_cnt += 3 + index
        return (
            self.observations,
            [np.asarray([index == 0], dtype=np.float32) for index in range(self.n_envs)],
            [np.asarray([index == 0], dtype=np.int32) for index in range(self.n_envs)],
            [np.asarray([index == 1], dtype=np.int32) for index in range(self.n_envs)],
            [{"success": index == 0} for index in range(self.n_envs)],
        )

    def close(self, clear_cache=True):
        self.closed_with = clear_cache


def test_native_vector_config_disables_artifact_collection(tmp_path: Path) -> None:
    _write_task_config(tmp_path)
    config = load_native_vector_config(
        robotwin_root=tmp_path,
        task_name="handover_block",
        task_config="demo_clean",
        step_limit=800,
        robotwin_eval_mode=False,
        scratch_dir=tmp_path / "scratch",
    )

    assert config["task_name"] == "handover_block"
    assert config["step_lim"] == 800
    assert config["eval_mode"] is False
    assert not config["collect_data"]
    assert not config["save_data"]
    assert not config["eval_video_log"]
    assert config["render_freq"] == 0
    assert Path(config["save_path"]).is_absolute()


def test_native_vector_adapter_normalizes_chunks_and_partial_resets(
    tmp_path: Path,
) -> None:
    _write_task_config(tmp_path)
    captured = {}

    def factory(**kwargs):
        captured.update(kwargs)
        captured["raw"] = _RawVectorEnvironment(
            n_envs=kwargs["n_envs"],
            task_config=kwargs["task_config"],
        )
        return captured["raw"]

    env = RoboTwinNativeVectorEnvironment(
        robotwin_root=tmp_path,
        task_name="handover_block",
        task_config="demo_clean",
        step_limit=800,
        robotwin_eval_mode=False,
        num_envs=2,
        initial_seeds=[10, 11],
        instruction="handover block",
        instruction_type="seen",
        scratch_dir=tmp_path / "scratch",
        vector_env_factory=factory,
    )

    observations = env.reset_all([10, 11])
    assert captured["env_seeds"] == [10, 11]
    assert env.lane_seeds == (10, 11)
    assert captured["task_config"]["eval_mode"] is False
    assert all(sub_env.task.eval_mode is False for sub_env in captured["raw"].envs)
    assert all(sub_env.task.step_lim == 800 for sub_env in captured["raw"].envs)
    assert captured["raw"].envs[0].create_instruction() == "handover block"
    assert observations[0].instruction == "handover block"
    assert set(observations[0].images) == set(CAMERA_NAMES)
    np.testing.assert_array_equal(observations[1].state, np.ones(14))

    transition = env.step(np.zeros((2, 5, 14), dtype=np.float32))
    np.testing.assert_array_equal(transition.rewards, [1.0, 0.0])
    np.testing.assert_array_equal(transition.terminated, [True, False])
    np.testing.assert_array_equal(transition.truncated, [False, True])
    np.testing.assert_array_equal(transition.success, [True, False])
    np.testing.assert_array_equal(transition.simulator_steps, [3, 4])

    reset = env.reset_lanes([1], [21])
    assert list(reset) == [1]
    assert captured["raw"].reset_calls[-1] == {
        "env_idx": [1],
        "env_seeds": [21],
    }
    assert captured["raw"].envs[0].task.take_action_cnt == 3
    assert captured["raw"].envs[1].task.take_action_cnt == 0

    env.close(clear_cache=True)
    assert captured["raw"].closed_with
    assert captured["raw"].env_thread_pool.shutdown_args == {
        "wait": True,
        "cancel_futures": True,
    }



def test_native_vector_adapter_rejects_runtime_mode_drift(tmp_path: Path) -> None:
    _write_task_config(tmp_path)

    class WrongModeEnvironment(_RawVectorEnvironment):
        def reset(self, **kwargs):
            super().reset(**kwargs)
            indices = kwargs.get("env_idx", range(self.n_envs))
            for index in indices:
                self.envs[index].task.eval_mode = True

    raw = WrongModeEnvironment(n_envs=2)
    env = RoboTwinNativeVectorEnvironment(
        robotwin_root=tmp_path,
        task_name="handover_block",
        task_config="demo_clean",
        step_limit=800,
        robotwin_eval_mode=False,
        num_envs=2,
        initial_seeds=[10, 11],
        instruction="handover block",
        instruction_type="seen",
        scratch_dir=tmp_path / "scratch",
        vector_env_factory=lambda **_kwargs: raw,
    )

    with pytest.raises(RoboTwinRuntimeError, match="eval_mode=True"):
        env.reset_all([10, 11])
    env.close()


def test_native_vector_adapter_records_unique_stable_seed_advances(
    tmp_path: Path,
) -> None:
    _write_task_config(tmp_path)

    class AdvancingSeedEnvironment(_RawVectorEnvironment):
        def reset(self, **kwargs):
            super().reset(**kwargs)
            indices = list(kwargs.get("env_idx", range(self.n_envs)))
            for index in indices:
                if self.envs[index].task.ep_num == 10:
                    self.envs[index].task.ep_num += 1

    raw = AdvancingSeedEnvironment(n_envs=2)
    env = RoboTwinNativeVectorEnvironment(
        robotwin_root=tmp_path,
        task_name="handover_block",
        task_config="demo_clean",
        step_limit=800,
        robotwin_eval_mode=False,
        num_envs=2,
        initial_seeds=[10, 11],
        instruction="handover block",
        instruction_type="seen",
        scratch_dir=tmp_path / "scratch",
        vector_env_factory=lambda **_kwargs: raw,
    )

    env.reset_all([10, 11])
    assert env.lane_seeds == (11, 12)
    assert raw.reset_calls == [
        {"env_seeds": [10, 11]},
        {"env_idx": [1], "env_seeds": [12]},
    ]
    env.close()


def test_native_vector_adapter_rejects_backward_seed_drift(tmp_path: Path) -> None:
    _write_task_config(tmp_path)

    class BackwardSeedEnvironment(_RawVectorEnvironment):
        def reset(self, **kwargs):
            super().reset(**kwargs)
            indices = list(kwargs.get("env_idx", range(self.n_envs)))
            self.envs[indices[0]].task.ep_num -= 1

    raw = BackwardSeedEnvironment(n_envs=2)
    env = RoboTwinNativeVectorEnvironment(
        robotwin_root=tmp_path,
        task_name="handover_block",
        task_config="demo_clean",
        step_limit=800,
        robotwin_eval_mode=False,
        num_envs=2,
        initial_seeds=[10, 11],
        instruction="handover block",
        instruction_type="seen",
        scratch_dir=tmp_path / "scratch",
        vector_env_factory=lambda **_kwargs: raw,
    )

    with pytest.raises(RoboTwinRuntimeError, match="expected seed >= 10"):
        env.reset_all([10, 11])
    env.close()


def test_native_vector_adapter_rejects_invalid_chunk_shape(tmp_path: Path) -> None:
    _write_task_config(tmp_path)
    raw = _RawVectorEnvironment(n_envs=2)
    env = RoboTwinNativeVectorEnvironment(
        robotwin_root=tmp_path,
        task_name="handover_block",
        task_config="demo_clean",
        step_limit=800,
        robotwin_eval_mode=False,
        num_envs=2,
        initial_seeds=[10, 11],
        instruction="handover block",
        instruction_type="seen",
        scratch_dir=tmp_path / "scratch",
        vector_env_factory=lambda **_kwargs: raw,
    )

    with pytest.raises(ValueError, match="action_chunks"):
        env.step(np.zeros((2, 14), dtype=np.float32))
    env.close()


def test_native_vector_adapter_requires_full_reset_before_step(
    tmp_path: Path,
) -> None:
    _write_task_config(tmp_path)
    raw = _RawVectorEnvironment(n_envs=2)
    env = RoboTwinNativeVectorEnvironment(
        robotwin_root=tmp_path,
        task_name="handover_block",
        task_config="demo_clean",
        step_limit=800,
        robotwin_eval_mode=False,
        num_envs=2,
        initial_seeds=[10, 11],
        instruction="handover block",
        instruction_type="seen",
        scratch_dir=tmp_path / "scratch",
        vector_env_factory=lambda **_kwargs: raw,
    )

    with pytest.raises(RoboTwinRuntimeError, match=r"reset_all\(\) before step"):
        env.step(np.zeros((2, 5, 14), dtype=np.float32))
    with pytest.raises(RoboTwinRuntimeError, match=r"before reset_all\(\)"):
        env.reset_lanes([0], [20])

    env.reset_all([10, 11])
    env.step(np.zeros((2, 5, 14), dtype=np.float32))
    env.close()


def test_resolve_lane_simulator_steps_prefers_upstream_counter() -> None:
    transition = NativeVectorStep(
        observations=[],
        rewards=np.zeros(2, dtype=np.float32),
        terminated=np.zeros(2, dtype=bool),
        truncated=np.zeros(2, dtype=bool),
        success=np.zeros(2, dtype=bool),
        simulator_steps=np.asarray([17, 50], dtype=np.int64),
    )

    assert resolve_lane_simulator_steps(
        transition,
        0,
        previous_steps=0,
        execution_horizon=50,
        step_limit=100,
    ) == 17
    assert resolve_lane_simulator_steps(
        transition,
        1,
        previous_steps=0,
        execution_horizon=50,
        step_limit=40,
    ) == 40

    fallback = NativeVectorStep(
        observations=[],
        rewards=np.zeros(1, dtype=np.float32),
        terminated=np.zeros(1, dtype=bool),
        truncated=np.zeros(1, dtype=bool),
        success=np.zeros(1, dtype=bool),
    )
    assert resolve_lane_simulator_steps(
        fallback,
        0,
        previous_steps=17,
        execution_horizon=50,
        step_limit=100,
    ) == 67

    backwards = NativeVectorStep(
        observations=[],
        rewards=np.zeros(1, dtype=np.float32),
        terminated=np.zeros(1, dtype=bool),
        truncated=np.zeros(1, dtype=bool),
        success=np.zeros(1, dtype=bool),
        simulator_steps=np.asarray([16], dtype=np.int64),
    )
    with pytest.raises(RoboTwinRuntimeError, match="moved backwards"):
        resolve_lane_simulator_steps(
            backwards,
            0,
            previous_steps=17,
            execution_horizon=50,
            step_limit=100,
        )
