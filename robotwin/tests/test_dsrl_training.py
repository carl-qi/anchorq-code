from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from robotwin_benchmark.dsrl_training import (
    DSRLConfigurationError,
    _build_dsrl,
    _run_dsrl_evaluation,
    expand_dsrl_noise,
    load_dsrl_training_config,
    make_dsrl_observation,
)
from robotwin_benchmark.native_vector_dsrl_training import (
    run_native_vector_dsrl_training,
    select_dsrl_noise,
)
from robotwin_benchmark.observation_encoder import (
    DINO_MODEL_ID,
    DINO_MODEL_REVISION,
    ROBOT_STATE_NORMALIZATION,
)
from robotwin_benchmark.types import (
    CAMERA_NAMES,
    EnvironmentStep,
    RobotObservation,
)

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


def test_dsrl_direct_comparison_preset_matches_libero_e32() -> None:
    config = load_dsrl_training_config(
        BENCHMARK_ROOT
        / "configs"
        / "rl_dsrl_kl_e32_500k_envsteps.yaml"
    )

    assert config.total_outer_steps == 10000
    assert config.total_outer_steps * 50 == 500000
    assert config.rollout.num_envs == 8
    assert config.noise.dimension == 32
    assert config.noise.mode == "repeat_single_noise_across_horizon"
    assert config.observation.dinov2_model == DINO_MODEL_ID
    assert config.observation.dinov2_revision == DINO_MODEL_REVISION
    assert (
        config.observation.robot_state_normalization
        == ROBOT_STATE_NORMALIZATION
    )
    assert config.algorithm.learning_starts == 1000
    assert config.algorithm.actor_updates_per_transition == 1
    assert config.algorithm.critic_updates_per_actor_update == 10
    assert config.algorithm.gamma == pytest.approx(0.999**50)
    assert config.algorithm.batch_size == 16
    assert config.algorithm.num_critics == 10
    assert config.algorithm.n_critics_to_sample == 2
    assert config.algorithm.critic_reduction == "mean"
    assert config.algorithm.pooled_critic_features
    assert config.algorithm.observation_featurizer_dim == 384
    assert config.algorithm.actor_hidden_dims == (128, 128, 128)
    assert config.algorithm.critic_hidden_dims == (768, 512, 256)
    assert not config.algorithm.use_tanh_output
    assert config.algorithm.log_std_init == pytest.approx(np.log(0.01))
    assert not config.algorithm.train_actor_with_entropy
    assert not config.algorithm.train_critic_with_entropy
    assert not config.algorithm.train_actor_with_kl_divergence
    assert config.algorithm.gaussian_kl_reg == pytest.approx(0.1)
    assert config.algorithm.bc_weight == 0.0
    assert config.evaluation.frequency == 2000
    assert config.evaluation.num_episodes == 25
    assert config.output.checkpoint_every == 2000
    assert (
        config.total_outer_steps - config.algorithm.learning_starts
    ) * config.algorithm.actor_updates_per_transition == 9000
    assert (
        config.total_outer_steps - config.algorithm.learning_starts
    ) * config.algorithm.critic_updates_per_actor_update == 90000


def test_dsrl_config_rejects_vector_batch_straddling_learning_start(
    tmp_path,
) -> None:
    source = yaml.safe_load(
        (
            BENCHMARK_ROOT
            / "configs"
            / "rl_dsrl_kl_e32_500k_envsteps.yaml"
        ).read_text(encoding="utf-8")
    )
    source["algorithm"]["learning_starts"] = 1001
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")

    with pytest.raises(DSRLConfigurationError, match="cannot straddle"):
        load_dsrl_training_config(path)



def test_dsrl_config_rejects_checkpoint_boundary_between_vector_batches(
    tmp_path,
) -> None:
    source = yaml.safe_load(
        (
            BENCHMARK_ROOT
            / "configs"
            / "rl_dsrl_kl_e32_500k_envsteps.yaml"
        ).read_text(encoding="utf-8")
    )
    source["output"]["checkpoint_every"] = 2001
    path = tmp_path / "invalid-checkpoint.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")

    with pytest.raises(DSRLConfigurationError, match="checkpoint_every"):
        load_dsrl_training_config(path)


@pytest.mark.parametrize(
    ("section", "key"),
    [
        (None, "execution_horizon"),
        ("noise", "sigma"),
        ("observation", "image_size"),
        ("rollout", "num_lanes"),
        ("evaluation", "episodes"),
        ("algorithm", "action_noise"),
        ("algorithm", "actor_scheduler_name"),
        ("output", "save_every"),
    ],
)
def test_dsrl_config_rejects_unknown_keys(tmp_path, section, key) -> None:
    source = yaml.safe_load(
        (
            BENCHMARK_ROOT
            / "configs"
            / "rl_dsrl_kl_e32_500k_envsteps.yaml"
        ).read_text(encoding="utf-8")
    )
    (source if section is None else source[section])[key] = 1
    path = tmp_path / "unknown-key.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")

    name = "training config" if section is None else section
    with pytest.raises(
        DSRLConfigurationError,
        match=rf"{name} has unknown key\(s\) \['{key}'\]",
    ):
        load_dsrl_training_config(path)


def test_dsrl_noise_repeats_one_vector_across_pi05_horizon() -> None:
    noise = np.arange(64, dtype=np.float32).reshape(2, 32)

    expanded = expand_dsrl_noise(
        noise,
        action_horizon=50,
        noise_dim=32,
    )

    assert expanded.shape == (2, 50, 32)
    for horizon_index in range(50):
        np.testing.assert_array_equal(expanded[:, horizon_index], noise)


def test_dsrl_warmup_matches_libero_uniform_action_then_uses_actor() -> None:
    tensor_observation = {
        "robot_state": torch.zeros((2, 14), dtype=torch.float32)
    }

    class FakeActor:
        def __init__(self):
            self.calls = 0

        def act(self, observation, deterministic=False):
            assert observation is tensor_observation
            assert not deterministic
            self.calls += 1
            return torch.full((2, 32), 3.0), None

    actor = FakeActor()
    rng = np.random.default_rng(7)
    expected_rng = np.random.default_rng(7)
    warmup, warmup_metrics = select_dsrl_noise(
        actor,
        tensor_observation,
        rng,
        transitions_before_step=0,
        learning_starts=1000,
        noise_dim=32,
        action_bound=1.0,
    )

    np.testing.assert_array_equal(
        warmup,
        np.repeat(
            expected_rng.uniform(-1.0, 1.0, size=(1, 32)).astype(np.float32),
            2,
            axis=0,
        ),
    )
    np.testing.assert_array_equal(warmup[0], warmup[1])
    assert actor.calls == 0
    assert warmup_metrics["random_action_warmup_active"] == 1.0

    learned, learned_metrics = select_dsrl_noise(
        actor,
        tensor_observation,
        rng,
        transitions_before_step=1000,
        learning_starts=1000,
        noise_dim=32,
        action_bound=1.0,
    )

    np.testing.assert_array_equal(learned, np.full((2, 32), 3.0))
    assert actor.calls == 1
    assert learned_metrics["random_action_warmup_active"] == 0.0


def test_dsrl_builder_uses_shared_unsquashed_sac() -> None:
    from anchorq.modules.base.distributions import (
        DiagGaussianDistribution,
    )

    config = load_dsrl_training_config(
        BENCHMARK_ROOT
        / "configs"
        / "rl_dsrl_kl_e32_500k_envsteps.yaml"
    )
    config = replace(
        config,
        algorithm=replace(
            config.algorithm,
            num_critics=2,
            n_critics_to_sample=1,
            observation_featurizer_dim=8,
            actor_hidden_dims=(8, 8, 8),
            critic_hidden_dims=(8, 8),
            buffer_capacity=32,
        ),
    )

    algorithm, actor, buffer = _build_dsrl(
        config,
        device=torch.device("cpu"),
    )

    assert isinstance(actor.action_dist, DiagGaussianDistribution)
    assert actor.config.hidden_dims == (8, 8, 8)
    assert actor.log_std_layer.bias[0].item() == pytest.approx(np.log(0.01))
    assert len(algorithm.critic.critics) == 2
    assert algorithm.gamma == pytest.approx(0.999**50)
    assert not algorithm.compute_chunked_gamma
    assert algorithm.config.num_critic_updates_per_actor_update == 10
    assert algorithm.config.gaussian_kl_reg == pytest.approx(0.1)
    assert algorithm.config.n_critics_to_sample == 1
    assert algorithm.config.critic_reduction == "mean"
    assert not algorithm.config.train_actor_with_entropy
    assert not algorithm.config.train_critic_with_entropy
    assert not algorithm.config.train_actor_with_kl_divergence
    assert algorithm.config.bc_weight == 0.0
    assert len(buffer) == 0


def test_dsrl_observation_matches_candidate_q_without_bank(
    fake_observation_encoder,
) -> None:
    observation = make_dsrl_observation(
        _observation(64),
        observation_encoder=fake_observation_encoder,
    )

    assert tuple(observation) == ("robot_state", "dino_embedding")
    assert observation["robot_state"].shape == (14,)
    assert observation["dino_embedding"].shape == (6,)


def test_serial_dsrl_evaluation_reports_outer_decisions(
    monkeypatch,
    tmp_path,
    fake_observation_encoder,
) -> None:
    config = load_dsrl_training_config(
        BENCHMARK_ROOT
        / "configs"
        / "rl_dsrl_kl_e32_500k_envsteps.yaml"
    )
    config = replace(
        config,
        evaluation=replace(
            config.evaluation,
            num_episodes=2,
            record_video=False,
        ),
    )

    class FakePolicy:
        action_chunk_size = 50
        noise_dim = 32

        def reset(self):
            return None

        def predict_chunk(self, observation, noise=None):
            assert observation.instruction == "handover block"
            assert noise.shape == (50, 32)
            return np.zeros((50, 14), dtype=np.float32)

    class FakeActor(torch.nn.Module):
        def act(self, observation, deterministic=False):
            assert deterministic
            assert observation["robot_state"].shape == (1, 14)
            return torch.zeros((1, 32), dtype=torch.float32), None

    class FakeEnvironment:
        def __init__(self, **kwargs):
            self.step_limit = kwargs["step_limit"]
            self.steps = 0

        def reset(self, seed, episode_index, episode_info=None):
            del seed, episode_index, episode_info
            self.steps = 0
            return _observation(0)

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

    protocol = SimpleNamespace(
        simulator=SimpleNamespace(
            task_config="demo_clean",
            robotwin_eval_mode=False,
            clear_cache_frequency=10,
            resolve_step_limit=lambda task_limit: task_limit,
        ),
        instructions=SimpleNamespace(mode="task_name"),
        seeds=SimpleNamespace(instruction_seed_offset=0),
        policy=SimpleNamespace(execution_horizon=50),
    )
    task_spec = SimpleNamespace(name="handover_block", step_limit=100)

    metrics, episodes, timing = _run_dsrl_evaluation(
        config=config,
        protocol=protocol,
        task_spec=task_spec,
        robotwin_root=tmp_path,
        policy=FakePolicy(),
        actor=FakeActor(),
        observation_encoder=fake_observation_encoder,
        device=torch.device("cpu"),
        evaluation_round=1,
        environment_factory=FakeEnvironment,
    )

    assert metrics["avg_steps"] == pytest.approx(1.0)
    assert [episode["policy_decisions"] for episode in episodes] == [1, 1]
    assert [episode["simulator_steps"] for episode in episodes] == [2, 2]
    assert timing["policy_decisions"] == 2
    assert timing["simulator_steps"] == 4


def test_vector_dsrl_preserves_terminal_obs_reward_and_utd(
    monkeypatch,
    tmp_path: Path,
    fake_observation_encoder,
) -> None:
    config = load_dsrl_training_config(
        BENCHMARK_ROOT
        / "configs"
        / "rl_dsrl_kl_e32_500k_envsteps.yaml"
    )
    config = replace(
        config,
        task="handover_block",
        total_outer_steps=4,
        rollout=replace(config.rollout, num_envs=2),
        algorithm=replace(
            config.algorithm,
            learning_starts=2,
            critic_updates_per_actor_update=3,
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
        instance = None

        def __init__(self, **_kwargs):
            self.noise_calls = []
            self.__class__.instance = self

        def reset(self):
            return None

        def predict_chunks(self, observations, noise=None):
            assert len(observations) == 2
            assert noise.shape == (2, 50, 32)
            for horizon_index in range(1, 50):
                np.testing.assert_array_equal(
                    noise[:, horizon_index],
                    noise[:, 0],
                )
            self.noise_calls.append(noise.copy())
            return np.zeros((2, 50, 14), dtype=np.float32)

    class FakeActor:
        def __init__(self):
            self.calls = 0

        def act(self, observation, deterministic=False):
            assert observation["robot_state"].shape == (2, 14)
            assert observation["dino_embedding"].shape == (2, 6)
            assert not deterministic
            self.calls += 1
            return torch.full((2, 32), 7.0), None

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
            self._n_updates = 0

        def train_step(self, **kwargs):
            assert kwargs["logging_prefix"] == "online/policy"
            self.train_calls += 1
            self._n_updates += 1
            return {"critic_loss": float(self.train_calls)}

        def on_episode_success(self):
            self.success_calls += 1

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
            assert seeds == [930000, 930001]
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

    monkeypatch.setattr(
        "robotwin_benchmark.native_vector_dsrl_training.LeRobotPi05Policy",
        FakePolicy,
    )
    monkeypatch.setattr(
        "robotwin_benchmark.native_vector_dsrl_training.create_observation_encoder",
        lambda *_args, **_kwargs: fake_observation_encoder,
    )
    monkeypatch.setattr(
        "robotwin_benchmark.native_vector_dsrl_training."
        "RoboTwinNativeVectorEnvironment",
        FakeVectorEnvironment,
    )
    monkeypatch.setattr(
        "robotwin_benchmark.native_vector_dsrl_training."
        "checkpoint_files_from_lock",
        lambda _lock: {},
    )
    monkeypatch.setattr(
        "robotwin_benchmark.native_vector_dsrl_training.tokenizer_from_lock",
        lambda _lock: {"file": {}},
    )
    monkeypatch.setattr(
        "robotwin_benchmark.dsrl_training._build_dsrl",
        lambda *_args, **_kwargs: (algorithm, actor, buffer),
    )
    monkeypatch.setattr(
        "robotwin_benchmark.rl_training._save_checkpoint",
        lambda path, **kwargs: checkpoints.append((Path(path), kwargs)),
    )
    monkeypatch.setattr(
        "robotwin_benchmark.dsrl_training._run_dsrl_evaluation",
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
                "observation_seconds": 0.1,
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

    output_dir = run_native_vector_dsrl_training(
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
    assert [entry["reward"] for entry in buffer.entries] == [
        0.0,
        -1.0,
        -1.0,
        -1.0,
    ]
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
    assert actor.calls == 1
    assert algorithm.train_calls == 2
    assert algorithm.success_calls == 1
    assert len(FakePolicy.instance.noise_calls) == 2
    np.testing.assert_array_equal(
        FakePolicy.instance.noise_calls[1],
        np.full((2, 50, 32), 7.0),
    )
    assert FakeVectorEnvironment.instance.reset_calls == [
        ([0], [930002])
    ]
    assert FakeVectorEnvironment.instance.closed
    assert evaluations == [1]
    assert len((output_dir / "steps.jsonl").read_text().splitlines()) == 4
    assert len((output_dir / "vector_steps.jsonl").read_text().splitlines()) == 2
    assert len((output_dir / "episodes.jsonl").read_text().splitlines()) == 2
    summary = json.loads((output_dir / "summary.json").read_text())
    assert summary["outer_steps"] == 4
    assert summary["nominal_low_level_action_steps"] == 200
    assert summary["total_simulator_steps"] == 167
    assert summary["actor_update_calls"] == 2
    assert summary["critic_gradient_steps"] == 6
    assert summary["evaluations_completed"] == 1
    assert [path.name for path, _kwargs in checkpoints] == [
        "step_000002",
        "step_000004",
        "final",
    ]
