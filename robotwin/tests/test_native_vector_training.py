from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from robotwin_benchmark.cartesian_anchors import CartesianJointReferenceBatch
from robotwin_benchmark.native_vector_training import (
    run_native_vector_frs_candidate_q_training,
    stack_critic_observations,
)
from robotwin_benchmark.rl_training import (
    _run_candidate_q_evaluation,
    load_rl_training_config,
)
from robotwin_benchmark.types import (
    CAMERA_NAMES,
    EnvironmentStep,
    RobotObservation,
    training_reward,
)

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]


def test_training_reward_is_cost_to_go_like_libero() -> None:
    # -1 per outer decision, 0 on success, matching libero_pi0_wrapper.py's
    # `reward -= 1`. A {0, 1} success reward leaves Q unbounded above, and the
    # Candidate-Q target (argmax over the anchor bank, REDQ subset-min over
    # sampled target critics) then diverges: run 29rmc hit Q_mean 2.2e9.
    assert training_reward(True) == 0.0
    assert training_reward(False) == -1.0


def test_stack_critic_observations_keeps_lane_axis() -> None:
    observations = [
        {
            "state": np.full(3, lane, dtype=np.float32),
            "bank": np.full((2, 4), lane + 1, dtype=np.float16),
        }
        for lane in range(2)
    ]
    stacked = stack_critic_observations(observations, torch.device("cpu"))

    assert tuple(stacked["state"].shape) == (2, 3)
    assert tuple(stacked["bank"].shape) == (2, 2, 4)
    assert stacked["bank"].dtype == torch.float16


def test_stack_critic_observations_rejects_key_drift() -> None:
    with pytest.raises(ValueError, match="identical keys"):
        stack_critic_observations(
            [
                {"state": np.zeros(1, dtype=np.float32)},
                {"other": np.zeros(1, dtype=np.float32)},
            ],
            torch.device("cpu"),
        )


def _observation(value: int) -> RobotObservation:
    return RobotObservation(
        images={
            name: np.full((4, 5, 3), value, dtype=np.uint8)
            for name in CAMERA_NAMES
        },
        state=np.full(14, value, dtype=np.float32),
        instruction="handover block",
    )


def test_vector_training_preserves_terminal_obs_and_transition_accounting(
    monkeypatch,
    tmp_path: Path,
    fake_observation_encoder,
) -> None:
    config = load_rl_training_config(
        BENCHMARK_ROOT
        / "configs"
        / "rl_frs_candidate_q_product37_adabeta_adasigma_p10_500k_envsteps.yaml"
    )
    config = replace(
        config,
        task="handover_block",
        environment_seed_start=20000,
        total_outer_steps=4,
        # Full-chunk execution keeps the simulator-step arithmetic below simple;
        # the shipped configs execute 30 of the 50 actions.
        execution_horizon=50,
        rollout=replace(config.rollout, num_envs=2),
        # Anchor-only mode (particle_mode 'none'), matching FakeActor below,
        # which picks candidate indices instead of tilted latents.
        algorithm=replace(
            config.algorithm,
            learning_starts=2,
            updates_per_step=1,
            particle_mode="none",
            particle_count=0,
            particle_tilt_target=False,
            adaptive_beta_from_sigma_q=False,
            adaptive_sigma_from_sigma_q=False,
        ),
        evaluation=replace(
            config.evaluation,
            frequency=4,
            num_episodes=2,
        ),
        output=replace(config.output, checkpoint_every=2),
    )

    class FakePolicy:
        action_chunk_size = 50
        noise_dim = 32
        checkpoint_path = Path("/checkpoint")

        def __init__(self, **_kwargs):
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1

        def predict_chunks(self, observations, noise=None):
            assert noise.shape == (len(observations), 50, 32)
            return np.zeros((len(observations), 50, 14), dtype=np.float32)

        def reverse_flow(self, observations, reference_actions, *, num_steps):
            assert reference_actions.shape == (len(observations), 50, 14)
            assert num_steps == 10
            return np.zeros((len(observations), 50, 32), dtype=np.float32)

    class FakeMapper:
        def __init__(self):
            self.calls = []

        def map(self, current_actions, *, action_horizon):
            self.calls.append(current_actions.copy())
            actions = np.broadcast_to(
                current_actions[:, None, None, :],
                (len(current_actions), 36, action_horizon, 14),
            ).copy()
            shape = (len(current_actions), 12)
            return CartesianJointReferenceBatch(
                actions=actions,
                ik_success=np.ones(shape, dtype=bool),
                position_error_m=np.zeros(shape, dtype=np.float32),
                rotation_error=np.zeros(shape, dtype=np.float32),
                ik_seconds=0.01,
            )

    class FakeActor:
        def __init__(self):
            self._act_step = torch.zeros((), dtype=torch.long)
            self.emit_noise_vector = False
            self.eps_start = 1.0
            self.eps_end = 0.05
            self.eps_decay_steps = 10000
            self.num_actions = 37

        def act(self, observation, deterministic=False):
            assert observation["robot_state"].shape == (2, 14)
            assert observation["dino_embedding"].shape == (2, 6)
            assert observation["frs_z_candidates"].shape == (2, 37, 50, 32)
            assert deterministic
            return torch.full((2, 1), 7, dtype=torch.long), None

        def current_epsilon(self):
            fraction = min(1.0, self._act_step.item() / self.eps_decay_steps)
            return self.eps_start + fraction * (self.eps_end - self.eps_start)

        def last_diagnostics(self):
            return {"beta_eff": 1.5}

        def state_dict(self):
            return {}

    class FakeBuffer:
        def __init__(self):
            self.entries = []

        def add(self, **kwargs):
            self.entries.append(kwargs)

        def __len__(self):
            return len(self.entries)

    class FakeAlgorithm:
        def __init__(self):
            self.train_calls = 0
            self.success_calls = 0
            self.events = []
            self._n_updates = 0

        def train_step(self, **kwargs):
            assert kwargs["logging_prefix"] == "online/policy"
            self.train_calls += 1
            self._n_updates += 1
            self.events.append("train")
            return {"critic_loss": float(self.train_calls)}

        def on_episode_success(self):
            self.success_calls += 1
            self.events.append("success")

    class FakeVectorEnvironment:
        instance = None

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.step_calls = 0
            self.reset_calls = []
            self.closed = False
            self.seeds = list(kwargs["initial_seeds"])
            self.__class__.instance = self

        @property
        def lane_seeds(self):
            return tuple(self.seeds)

        def reset_all(self, seeds):
            assert seeds == [20000, 20001]
            self.seeds = list(seeds)
            return [_observation(0), _observation(1)]

        def step(self, chunks):
            from robotwin_benchmark.native_vector_env import NativeVectorStep

            assert chunks.shape == (2, 50, 14)
            self.step_calls += 1
            if self.step_calls == 1:
                return NativeVectorStep(
                    observations=[_observation(10), _observation(11)],
                    rewards=np.asarray([1.0, 0.0], dtype=np.float32),
                    terminated=np.asarray([True, False]),
                    truncated=np.asarray([False, False]),
                    success=np.asarray([True, False]),
                    simulator_steps=np.asarray([17, 50], dtype=np.int64),
                )
            return NativeVectorStep(
                observations=[_observation(20), _observation(21)],
                rewards=np.zeros(2, dtype=np.float32),
                terminated=np.zeros(2, dtype=bool),
                truncated=np.asarray([False, True]),
                success=np.zeros(2, dtype=bool),
                simulator_steps=np.asarray([50, 100], dtype=np.int64),
            )

        def reset_lanes(self, lane_indices, seeds):
            self.reset_calls.append((list(lane_indices), list(seeds)))
            for lane_index, seed in zip(lane_indices, seeds, strict=True):
                self.seeds[lane_index] = seed
            return {0: _observation(99)}

        def close(self, *, clear_cache=True):
            self.closed = clear_cache

    actor = FakeActor()
    buffer = FakeBuffer()
    algorithm = FakeAlgorithm()
    checkpoints = []
    evaluations = []
    mapper = FakeMapper()

    monkeypatch.setattr(
        "robotwin_benchmark.native_vector_training.LeRobotPi05Policy",
        FakePolicy,
    )
    monkeypatch.setattr(
        "robotwin_benchmark.native_vector_training.create_observation_encoder",
        lambda *_args, **_kwargs: fake_observation_encoder,
    )
    monkeypatch.setattr(
        "robotwin_benchmark.native_vector_training.RoboTwinNativeVectorEnvironment",
        FakeVectorEnvironment,
    )
    monkeypatch.setattr(
        "robotwin_benchmark.native_vector_training.create_bimanual_cartesian_joint_mapper",
        lambda **_kwargs: mapper,
    )
    monkeypatch.setattr(
        "robotwin_benchmark.native_vector_training.checkpoint_files_from_lock",
        lambda _lock: {},
    )
    monkeypatch.setattr(
        "robotwin_benchmark.native_vector_training.tokenizer_from_lock",
        lambda _lock: {"file": {}},
    )
    monkeypatch.setattr(
        "robotwin_benchmark.rl_training._build_candidate_q",
        lambda *_args, **_kwargs: (algorithm, actor, buffer),
    )
    monkeypatch.setattr(
        "robotwin_benchmark.rl_training._save_checkpoint",
        lambda path, **kwargs: checkpoints.append((Path(path), kwargs)),
    )
    monkeypatch.setattr(
        "robotwin_benchmark.rl_training._run_candidate_q_evaluation",
        lambda **kwargs: (
            {
                "avg_reward": 0.5,
                "std_reward": 0.5,
                "min_reward": 0.0,
                "max_reward": 1.0,
                "avg_steps": 75.0,
                "success_rate": 0.5,
                "num_eval_episodes": 2,
            },
            [
                {
                    "evaluation_round": kwargs["evaluation_round"],
                    "episode_index": index,
                    "environment_seed": 9000000 + index,
                    "success": index == 0,
                    "return": float(index == 0),
                    "policy_decisions": 2,
                    "simulator_steps": 75,
                    "elapsed_seconds": 1.0,
                }
                for index in range(2)
            ],
            evaluations.append(kwargs["evaluation_round"])
            or {
                "evaluation_round": kwargs["evaluation_round"],
                "elapsed_seconds": 2.0,
                "candidate_bank_seconds": 0.5,
                "policy_inference_seconds": 0.5,
                "simulator_seconds": 1.0,
                "policy_decisions": 4,
                "simulator_steps": 150,
            },
        ),
    )

    protocol = SimpleNamespace(
        name="test-protocol",
        revisions=SimpleNamespace(checkpoint="revision"),
        simulator=SimpleNamespace(
            expert_prefilter=False,
            task_config="demo_clean",
            robotwin_eval_mode=False,
            resolve_step_limit=lambda task_limit: task_limit,
        ),
        instructions=SimpleNamespace(
            mode="task_name",
            instruction_type="seen",
        ),
        policy=SimpleNamespace(
            model_id="checkpoint",
            action_chunk_size=50,
            execution_horizon=50,
            inference_steps=10,
            compile_model=False,
        ),
    )
    task_spec = SimpleNamespace(name="handover_block", step_limit=100)

    output_dir = run_native_vector_frs_candidate_q_training(
        config=config,
        protocol=protocol,
        task_spec=task_spec,
        runtime_lock={},
        robotwin_root=tmp_path,
        checkpoint=None,
        device="cpu",
        output_root=tmp_path / "outputs",
    )

    assert len(buffer.entries) == 4
    assert [entry["episode_id"] for entry in buffer.entries] == [0, 1, 2, 1]
    assert all(entry["action"].shape == (1,) for entry in buffer.entries)
    assert all(entry["action"].dtype == np.int64 for entry in buffer.entries)
    assert all(0 <= int(entry["action"][0]) < 37 for entry in buffer.entries)
    contract = json.loads((output_dir / "run_metadata.json").read_text())[
        "algorithm_contract"
    ]
    assert contract["particle_tilting"] is False
    assert contract["replay_action"] == "discrete candidate index"
    # Buffer rewards are cost-to-go and derive from `success`, NOT from the
    # env's `rewards` array (which is 1.0 for the first lane's success step).
    # Entry order is (step1 lane0 success, step1 lane1, step2 lane0, step2 lane1).
    assert [entry["reward"] for entry in buffer.entries] == [0.0, -1.0, -1.0, -1.0]
    assert [entry["done"] for entry in buffer.entries] == [
        True,
        False,
        False,
        False,
    ]
    assert [entry["truncated"] for entry in buffer.entries] == [
        False,
        False,
        False,
        True,
    ]
    np.testing.assert_array_equal(
        buffer.entries[0]["next_obs"]["robot_state"],
        np.full(14, 10, dtype=np.float32),
    )
    assert actor._act_step.item() == 4
    assert algorithm.train_calls == 2
    assert algorithm.success_calls == 1
    assert algorithm.events[:3] == ["success", "train", "train"]
    assert [call.shape for call in mapper.calls] == [
        (2, 14),
        (2, 14),
        (1, 14),
        (2, 14),
    ]
    assert FakeVectorEnvironment.instance.kwargs["robotwin_eval_mode"] is False
    assert FakeVectorEnvironment.instance.reset_calls == [([0], [20002])]
    assert FakeVectorEnvironment.instance.closed
    assert len((output_dir / "steps.jsonl").read_text().splitlines()) == 4
    assert len((output_dir / "vector_steps.jsonl").read_text().splitlines()) == 2
    assert len((output_dir / "episodes.jsonl").read_text().splitlines()) == 2
    assert len((output_dir / "evaluations.jsonl").read_text().splitlines()) == 1
    assert (
        len((output_dir / "evaluation_episodes.jsonl").read_text().splitlines())
        == 2
    )
    assert evaluations == [1]
    step_records = [
        json.loads(line)
        for line in (output_dir / "steps.jsonl").read_text().splitlines()
    ]
    assert [record["chunk_len_executed"] for record in step_records] == [
        17,
        50,
        50,
        50,
    ]
    assert [entry["info"]["chunk_len_executed"] for entry in buffer.entries] == [
        17,
        50,
        50,
        50,
    ]
    summary = json.loads((output_dir / "summary.json").read_text())
    assert summary["num_envs"] == 2
    assert summary["outer_steps"] == 4
    assert summary["nominal_low_level_action_steps"] == 200
    assert summary["total_simulator_steps"] == 167
    assert summary["vector_steps"] == 2
    assert summary["gradient_updates"] == 2
    assert summary["evaluations_completed"] == 1
    assert [path.name for path, _kwargs in checkpoints] == [
        "step_000002",
        "step_000004",
        "final",
    ]


def test_candidate_q_evaluation_preserves_actor_step_and_uses_fixed_seeds(
    monkeypatch,
    tmp_path: Path,
    fake_observation_encoder,
) -> None:
    config = load_rl_training_config(
        BENCHMARK_ROOT
        / "configs"
        / "rl_frs_candidate_q_product37_adabeta_adasigma_p10_500k_envsteps.yaml"
    )
    config = replace(
        config,
        evaluation=replace(
            config.evaluation,
            num_episodes=2,
            environment_seed_start=9100000,
            record_video=True,
            video_episodes=1,
            video_fps=10,
        ),
    )
    recorded_frames = []

    class FakeVideoRecorder:
        def __init__(self, path, fps):
            self.path = path
            self.fps = fps

        def __enter__(self):
            return self

        def add(self, frame):
            if self.path is not None:
                recorded_frames.append(np.asarray(frame).copy())

        def __exit__(self, exc_type, exc_value, traceback_value):
            del exc_type, exc_value, traceback_value

    monkeypatch.setattr(
        "robotwin_benchmark.rl_training.VideoRecorder",
        FakeVideoRecorder,
    )

    class FakePolicy:
        action_chunk_size = 50
        noise_dim = 32

        def __init__(self):
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1

        def reverse_flow(self, observations, reference_actions, *, num_steps):
            assert num_steps == 10
            return np.zeros(
                (len(observations), self.action_chunk_size, self.noise_dim),
                dtype=np.float32,
            )

        def predict_chunk(self, observation, noise=None):
            assert noise.shape == (self.action_chunk_size, self.noise_dim)
            return np.zeros((self.action_chunk_size, 14), dtype=np.float32)

    class FakeMapper:
        def map(self, current_actions, *, action_horizon):
            shape = (len(current_actions), 12)
            return CartesianJointReferenceBatch(
                actions=np.zeros(
                    (len(current_actions), 36, action_horizon, 14),
                    dtype=np.float32,
                ),
                ik_success=np.ones(shape, dtype=bool),
                position_error_m=np.zeros(shape, dtype=np.float32),
                rotation_error=np.zeros(shape, dtype=np.float32),
                ik_seconds=0.0,
            )

    class FakeActor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("_act_step", torch.tensor(17))

        def act(self, observation, deterministic=False):
            assert deterministic
            assert observation["frs_z_candidates"].shape == (1, 37, 50, 32)
            return torch.zeros((1, 50, 32)), None

    seen_seeds = []

    class FakeEnvironment:
        def __init__(self, **kwargs):
            self.step_limit = kwargs["step_limit"]
            self.steps = 0

        def reset(self, seed, episode_index, episode_info=None):
            del episode_index, episode_info
            seen_seeds.append(seed)
            self.steps = 0
            return _observation(seed % 255)

        def step(self, action):
            assert action.shape == (14,)
            self.steps += 1
            success = self.steps == 2
            return EnvironmentStep(
                observation=_observation(self.steps),
                reward=float(success),
                terminated=success,
                truncated=False,
                success=success,
                simulator_steps=self.steps,
            )

        def close(self, clear_cache=False):
            del clear_cache

    policy = FakePolicy()
    actor = FakeActor()
    protocol = SimpleNamespace(
        simulator=SimpleNamespace(
            task_config="demo_clean",
            robotwin_eval_mode=False,
            clear_cache_frequency=10,
            resolve_step_limit=lambda task_limit: task_limit,
        ),
        instructions=SimpleNamespace(mode="task_name"),
        seeds=SimpleNamespace(instruction_seed_offset=0),
        policy=SimpleNamespace(execution_horizon=50, action_chunk_size=50),
    )
    task_spec = SimpleNamespace(name="handover_block", step_limit=100)

    metrics, episodes, timing = _run_candidate_q_evaluation(
        config=config,
        protocol=protocol,
        task_spec=task_spec,
        robotwin_root=tmp_path,
        policy=policy,
        anchor_mapper=FakeMapper(),
        actor=actor,
        observation_encoder=fake_observation_encoder,
        device=torch.device("cpu"),
        evaluation_round=3,
        video_dir=tmp_path / "evaluation_videos",
        environment_factory=FakeEnvironment,
    )

    assert metrics["success_rate"] == pytest.approx(1.0)
    assert metrics["avg_steps"] == pytest.approx(1.0)
    assert metrics["num_eval_episodes"] == 2
    assert [record["environment_seed"] for record in episodes] == [
        9100000,
        9100001,
    ]
    assert seen_seeds == [9100000, 9100001]
    assert episodes[0]["video_path"].endswith(
        "evaluation_videos/round_0003/episode_000.mp4"
    )
    assert episodes[1]["video_path"] is None
    assert len(recorded_frames) == 3
    assert timing["simulator_steps"] == 4
    assert actor._act_step.item() == 17
    assert actor.training
    assert policy.reset_calls == 3
