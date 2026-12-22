from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import torch

from robotwin_benchmark.cartesian_anchors import CartesianJointReferenceBatch
from robotwin_benchmark.dsrl_training import (
    _run_dsrl_evaluation,
    load_dsrl_training_config,
)
from robotwin_benchmark.native_vector_env import NativeVectorStep
from robotwin_benchmark.rl_training import (
    _run_candidate_q_evaluation,
    load_rl_training_config,
)
from robotwin_benchmark.types import CAMERA_NAMES, RobotObservation

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]


def _observation(value: int) -> RobotObservation:
    return RobotObservation(
        images={
            name: np.full((4, 5, 3), value, dtype=np.uint8)
            for name in CAMERA_NAMES
        },
        state=np.full(14, value, dtype=np.float32),
        instruction="handover block",
    )


class _FakeVectorEnvironment:
    instance = None

    def __init__(self, *, num_envs, initial_seeds, **kwargs):
        self.num_envs = num_envs
        self.kwargs = kwargs
        self.seeds = list(initial_seeds)
        self.reset_calls = []
        self.closed = False
        self.__class__.instance = self

    @property
    def lane_seeds(self):
        return tuple(self.seeds)

    def reset_all(self, seeds):
        self.seeds = list(seeds)
        return [_observation(seed % 100) for seed in seeds]

    def reset_lanes(self, lane_indices, seeds):
        self.reset_calls.append((list(lane_indices), list(seeds)))
        replacements = {}
        for lane_index, seed in zip(lane_indices, seeds, strict=True):
            self.seeds[lane_index] = seed
            replacements[lane_index] = _observation(seed % 100)
        return replacements

    def step(self, chunks):
        assert chunks.shape == (self.num_envs, 50, 14)
        success = np.asarray(
            [seed % 2 == 0 for seed in self.seeds],
            dtype=bool,
        )
        return NativeVectorStep(
            observations=[
                _observation((seed + 1) % 100) for seed in self.seeds
            ],
            rewards=success.astype(np.float32),
            terminated=np.ones(self.num_envs, dtype=bool),
            truncated=np.zeros(self.num_envs, dtype=bool),
            success=success,
            simulator_steps=np.full(self.num_envs, 50, dtype=np.int64),
        )

    def close(self, *, clear_cache=True):
        self.closed = clear_cache


class _FakePolicy:
    action_chunk_size = 50
    noise_dim = 32

    def __init__(self):
        self.reset_calls = 0
        self.predict_batch_sizes = []

    def reset(self):
        self.reset_calls += 1

    def reverse_flow(self, observations, reference_actions, *, num_steps):
        assert reference_actions.shape == (len(observations), 50, 14)
        assert num_steps == 10
        return np.zeros((len(observations), 50, 32), dtype=np.float32)

    def predict_chunks(self, observations, noise=None):
        self.predict_batch_sizes.append(len(observations))
        assert noise.shape == (len(observations), 50, 32)
        return np.zeros((len(observations), 50, 14), dtype=np.float32)


class _FakeMapper:
    def map(self, current_actions, *, action_horizon):
        batch_size = len(current_actions)
        return CartesianJointReferenceBatch(
            actions=np.zeros(
                (batch_size, 36, action_horizon, 14),
                dtype=np.float32,
            ),
            # IK runs once per (arm, direction): 12 queries for 36 chunks.
            ik_success=np.ones((batch_size, 12), dtype=bool),
            position_error_m=np.zeros((batch_size, 12), dtype=np.float32),
            rotation_error=np.zeros((batch_size, 12), dtype=np.float32),
            ik_seconds=0.0,
        )


class _FakeCandidateActor:
    def __init__(self):
        self.training = True
        self._act_step = torch.tensor(17, dtype=torch.long)
        self._last_diagnostics = {"before": 1.0}
        self.batch_sizes = []

    def eval(self):
        self.training = False

    def train(self, mode=True):
        self.training = mode

    def act(self, observation, deterministic=False):
        assert deterministic
        candidates = observation["frs_z_candidates"]
        self.batch_sizes.append(candidates.shape[0])
        self._act_step += 1
        self._last_diagnostics = {"during": 1.0}
        return torch.zeros((candidates.shape[0], 1), dtype=torch.long), None


class _FakeDSRLActor:
    def __init__(self):
        self.training = True
        self.batch_sizes = []

    def eval(self):
        self.training = False

    def train(self, mode=True):
        self.training = mode

    def act(self, observation, deterministic=False):
        assert deterministic
        batch_size = observation["robot_state"].shape[0]
        self.batch_sizes.append(batch_size)
        return torch.zeros((batch_size, 32), dtype=torch.float32), None


class _FakeVideoRecorder:
    instances: ClassVar[list[_FakeVideoRecorder]] = []

    def __init__(self, path, fps=10):
        self.path = path
        self.fps = fps
        self.frames = []
        self.closed = False
        self.__class__.instances.append(self)

    def __enter__(self):
        return self

    def add(self, frame):
        self.frames.append(np.asarray(frame).copy())

    def __exit__(self, *_args):
        self.closed = True


def _protocol():
    return SimpleNamespace(
        simulator=SimpleNamespace(
            task_config="demo_clean",
            robotwin_eval_mode=False,
            resolve_step_limit=lambda task_limit: task_limit,
        ),
        instructions=SimpleNamespace(
            instruction_type="seen",
        ),
        policy=SimpleNamespace(
            execution_horizon=50,
            action_chunk_size=50,
        ),
    )


def test_candidate_q_vector_evaluation_refills_lanes_and_preserves_state(
    monkeypatch,
    tmp_path,
    fake_observation_encoder,
) -> None:
    config = load_rl_training_config(
        BENCHMARK_ROOT
        / "configs"
        / "rl_frs_candidate_q_product37_adabeta_adasigma_p10_500k_envsteps.yaml"
    )
    config = replace(
        config,
        execution_horizon=50,
        rollout=replace(config.rollout, num_envs=2),
        evaluation=replace(
            config.evaluation,
            num_episodes=5,
            environment_seed_start=100,
            record_video=True,
            video_episodes=1,
        ),
    )
    monkeypatch.setattr(
        "robotwin_benchmark.native_vector_evaluation.VideoRecorder",
        _FakeVideoRecorder,
    )
    _FakeVideoRecorder.instances.clear()
    policy = _FakePolicy()
    actor = _FakeCandidateActor()

    metrics, episodes, timing = _run_candidate_q_evaluation(
        config=config,
        protocol=_protocol(),
        task_spec=SimpleNamespace(name="handover_block", step_limit=100),
        robotwin_root=tmp_path,
        policy=policy,
        anchor_mapper=_FakeMapper(),
        actor=actor,
        observation_encoder=fake_observation_encoder,
        device=torch.device("cpu"),
        evaluation_round=3,
        video_dir=tmp_path / "evaluation_videos",
        vector_environment_factory=_FakeVectorEnvironment,
    )

    assert metrics["num_eval_episodes"] == 5
    assert metrics["success_rate"] == pytest.approx(3.0 / 5.0)
    assert metrics["avg_steps"] == pytest.approx(1.0)
    assert [episode["environment_seed"] for episode in episodes] == [
        100,
        101,
        102,
        103,
        104,
    ]
    assert [episode["episode_index"] for episode in episodes] == list(range(5))
    assert timing["num_envs"] == 2
    assert timing["vector_step_calls"] == 3
    assert timing["simulator_steps"] == 250
    assert policy.predict_batch_sizes == [2, 2, 1]
    assert actor.batch_sizes == [2, 2, 1]
    assert actor._act_step.item() == 17
    assert actor._last_diagnostics == {"before": 1.0}
    assert actor.training
    assert policy.reset_calls == 2
    assert _FakeVectorEnvironment.instance.kwargs["robotwin_eval_mode"] is False
    assert _FakeVectorEnvironment.instance.reset_calls == [
        ([0, 1], [102, 103]),
        ([0, 1], [104, 106]),
    ]
    assert _FakeVectorEnvironment.instance.closed
    assert len(_FakeVideoRecorder.instances) == 1
    assert len(_FakeVideoRecorder.instances[0].frames) == 2
    assert _FakeVideoRecorder.instances[0].closed
    assert episodes[0]["video_path"].endswith(
        "evaluation_videos/round_0003/episode_000.mp4"
    )


def test_episode_sink_persists_completed_episodes_before_next_step(tmp_path):
    from robotwin_benchmark.native_vector_evaluation import _run_native_vector_evaluation

    config = load_rl_training_config(
        BENCHMARK_ROOT
        / "configs"
        / "rl_frs_candidate_q_product37_adabeta_adasigma_p10_500k_envsteps.yaml"
    )
    config = replace(
        config,
        rollout=replace(config.rollout, num_envs=2),
        evaluation=replace(
            config.evaluation, num_episodes=5, environment_seed_start=100,
            record_video=False,
        ),
    )
    saved = []
    calls = 0

    def actions(lanes):
        nonlocal calls
        assert len(saved) == 2 * calls
        calls += 1
        return np.zeros((len(lanes), 50, 14), dtype=np.float32), {}

    _, episodes, _ = _run_native_vector_evaluation(
        config=config, protocol=_protocol(),
        task_spec=SimpleNamespace(name="handover_block", step_limit=100),
        robotwin_root=tmp_path, policy=_FakePolicy(), evaluation_round=1,
        video_dir=None, action_builder=actions,
        vector_environment_factory=_FakeVectorEnvironment,
        episode_sink=saved.append,
    )
    assert saved == episodes


def test_dsrl_vector_evaluation_uses_same_episode_schedule(
    tmp_path,
    fake_observation_encoder,
) -> None:
    config = load_dsrl_training_config(
        BENCHMARK_ROOT / "configs" / "rl_dsrl_kl_e32_500k_envsteps.yaml"
    )
    config = replace(
        config,
        rollout=replace(config.rollout, num_envs=2),
        evaluation=replace(
            config.evaluation,
            num_episodes=5,
            environment_seed_start=100,
            record_video=False,
        ),
    )
    policy = _FakePolicy()
    actor = _FakeDSRLActor()

    metrics, episodes, timing = _run_dsrl_evaluation(
        config=config,
        protocol=_protocol(),
        task_spec=SimpleNamespace(name="handover_block", step_limit=100),
        robotwin_root=tmp_path,
        policy=policy,
        actor=actor,
        observation_encoder=fake_observation_encoder,
        device=torch.device("cpu"),
        evaluation_round=4,
        vector_environment_factory=_FakeVectorEnvironment,
    )

    assert metrics["num_eval_episodes"] == 5
    assert metrics["success_rate"] == pytest.approx(3.0 / 5.0)
    assert metrics["avg_steps"] == pytest.approx(1.0)
    assert [episode["environment_seed"] for episode in episodes] == [
        100,
        101,
        102,
        103,
        104,
    ]
    assert timing["num_envs"] == 2
    assert timing["vector_step_calls"] == 3
    assert policy.predict_batch_sizes == [2, 2, 1]
    assert actor.batch_sizes == [2, 2, 1]
    assert actor.training
    assert policy.reset_calls == 2
