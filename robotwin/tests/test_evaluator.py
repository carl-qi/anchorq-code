from __future__ import annotations

import warnings

import numpy as np
import pytest

from robotwin_benchmark.cli import (
    _acquire_evaluation_task_locks,
    _base_pi05_eval_metrics,
    _release_evaluation_task_locks,
)
from robotwin_benchmark.config import ConfigurationError
from robotwin_benchmark.evaluator import (
    run_episode,
    run_vector_batch,
    run_vector_episodes,
    unstable_reset_seeds,
)
from robotwin_benchmark.types import (
    CAMERA_NAMES,
    EnvironmentStep,
    EpisodeSpec,
    RobotObservation,
)


def observation() -> RobotObservation:
    return RobotObservation(
        images={name: np.zeros((2, 3, 3), dtype=np.uint8) for name in CAMERA_NAMES},
        state=np.zeros(14, dtype=np.float32),
        instruction="test instruction",
    )


class FakePolicy:
    action_chunk_size = 50
    noise_dim = 32

    def __init__(self):
        self.noises: list[np.ndarray | None] = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def predict_chunk(self, obs, noise=None):
        assert obs.instruction == "test instruction"
        self.noises.append(None if noise is None else noise.copy())
        return np.zeros((50, 14), dtype=np.float32)


class FakeEnvironment:
    task_name = "fake"

    def __init__(self, *, step_limit: int, success_at: int | None):
        self.step_limit = step_limit
        self.success_at = success_at
        self.steps = 0
        self.close_values: list[bool] = []
        self.episode_info = None

    def reset(self, seed, episode_index, episode_info=None):
        assert seed >= 0
        assert episode_index >= 0
        self.episode_info = episode_info
        self.steps = 0
        return observation()

    def step(self, action):
        assert action.shape == (14,)
        self.steps += 1
        success = self.steps == self.success_at
        return EnvironmentStep(
            observation=observation(),
            reward=float(success),
            terminated=success,
            truncated=self.steps >= self.step_limit and not success,
            success=success,
            simulator_steps=self.steps,
        )

    def close(self, clear_cache=False):
        self.close_values.append(clear_cache)


def _run(env, policy, **overrides):
    kwargs = {
        "env": env,
        "policy": policy,
        "protocol": "protocol",
        "task": "fake",
        "split": "reproduction",
        "seed": 1,
        "episode_index": 0,
        "inference_seed": 123,
        "execution_horizon": 50,
        "noise_mode": "explicit_numpy",
        "clear_cache_on_close": True,
    }
    kwargs.update(overrides)
    return run_episode(**kwargs)


def test_episode_stops_inside_chunk_on_success() -> None:
    env = FakeEnvironment(step_limit=10, success_at=3)
    policy = FakePolicy()

    result = _run(env, policy)

    assert result.status == "completed"
    assert result.success
    assert result.policy_decisions == 1
    assert result.simulator_steps == 3
    assert env.close_values == [True]


def test_policy_decisions_and_simulator_steps_are_distinct() -> None:
    env = FakeEnvironment(step_limit=8, success_at=5)
    policy = FakePolicy()

    result = _run(env, policy, execution_horizon=2)

    assert result.success
    assert result.policy_decisions == 3
    assert result.simulator_steps == 5


def test_episode_never_overshoots_task_limit() -> None:
    env = FakeEnvironment(step_limit=7, success_at=None)
    policy = FakePolicy()

    result = _run(env, policy)

    assert not result.success
    assert result.status == "completed"
    assert result.simulator_steps == 7
    assert result.policy_decisions == 1


def test_episode_stops_on_early_truncation() -> None:
    class EarlyTruncationEnvironment(FakeEnvironment):
        def step(self, action):
            transition = super().step(action)
            return EnvironmentStep(
                observation=transition.observation,
                reward=transition.reward,
                terminated=False,
                truncated=self.steps == 3,
                success=False,
                simulator_steps=transition.simulator_steps,
            )

    result = _run(EarlyTruncationEnvironment(step_limit=10, success_at=None), FakePolicy())

    assert result.status == "completed"
    assert not result.success
    assert result.simulator_steps == 3
    assert result.policy_decisions == 1


def test_inference_noise_is_reproducible() -> None:
    first_policy = FakePolicy()
    second_policy = FakePolicy()
    _run(FakeEnvironment(step_limit=2, success_at=None), first_policy)
    _run(FakeEnvironment(step_limit=2, success_at=None), second_policy)

    np.testing.assert_array_equal(first_policy.noises[0], second_policy.noises[0])


def test_policy_rng_mode_defers_noise_sampling_to_policy() -> None:
    policy = FakePolicy()
    _run(
        FakeEnvironment(step_limit=2, success_at=None),
        policy,
        noise_mode="policy_rng",
    )

    assert policy.noises == [None]


def test_validated_episode_info_is_forwarded_to_reset() -> None:
    env = FakeEnvironment(step_limit=2, success_at=None)
    _run(env, FakePolicy(), episode_info={"{A}": "object"})
    assert env.episode_info == {"{A}": "object"}


def test_counter_contract_failure_is_recorded() -> None:
    class BrokenEnvironment(FakeEnvironment):
        def step(self, action):
            transition = super().step(action)
            return EnvironmentStep(
                observation=transition.observation,
                reward=transition.reward,
                terminated=transition.terminated,
                truncated=transition.truncated,
                success=transition.success,
                simulator_steps=transition.simulator_steps + 1,
            )

    result = _run(BrokenEnvironment(step_limit=3, success_at=None), FakePolicy())

    assert result.status == "error"
    assert "increase by exactly one" in result.error


def test_base_pi05_eval_metrics_match_libero_eval_names() -> None:
    metrics = _base_pi05_eval_metrics(
        {
            "episodes": 5,
            "successes": 2,
            "mean_policy_decisions": 7.5,
        }
    )

    assert metrics == {
        "avg_reward": pytest.approx(0.4),
        "std_reward": pytest.approx(np.sqrt(0.24)),
        "min_reward": 0.0,
        "max_reward": 1.0,
        "avg_steps": pytest.approx(7.5),
        "success_rate": pytest.approx(0.4),
        "num_eval_episodes": 5,
    }


def test_task_output_lock_rejects_concurrent_worker(tmp_path) -> None:
    task_root = tmp_path / "reproduction" / "handover_block"
    first = _acquire_evaluation_task_locks([task_root])
    try:
        with pytest.raises(ConfigurationError, match="already owns"):
            _acquire_evaluation_task_locks([task_root])
    finally:
        _release_evaluation_task_locks(first)

    second = _acquire_evaluation_task_locks([task_root])
    _release_evaluation_task_locks(second)


def vector_observation(batch_size: int) -> dict:
    return {
        "pixels": {
            name: np.zeros((batch_size, 2, 3, 3), dtype=np.uint8)
            for name in CAMERA_NAMES
        },
        "agent_pos": np.zeros((batch_size, 14), dtype=np.float32),
    }


class FakeBatchedPolicy:
    action_chunk_size = 4
    noise_dim = 3

    def __init__(self):
        self.noises: list[np.ndarray | None] = []
        self.batch_sizes: list[int] = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def predict_chunks(self, observations, noise=None):
        self.batch_sizes.append(len(observations))
        self.noises.append(None if noise is None else noise.copy())
        assert all(obs.instruction == "vector instruction" for obs in observations)
        return np.zeros((len(observations), self.action_chunk_size, 14), dtype=np.float32)


class FakeVectorEnvironment:
    def __init__(self, *, success_at: list[int | None], step_limit: int):
        self.num_envs = len(success_at)
        self.success_at = success_at
        self.step_limit = step_limit
        self.reset_calls: list[tuple[list[int], dict]] = []
        self.close_count = 0
        self.steps = np.zeros(self.num_envs, dtype=np.int64)
        self.done = np.zeros(self.num_envs, dtype=bool)
        self.success = np.zeros(self.num_envs, dtype=bool)

    def reset(self, *, seed, options=None):
        self.reset_calls.append((list(seed), dict(options or {})))
        self.steps[:] = 0
        self.done[:] = False
        self.success[:] = False
        return vector_observation(self.num_envs), {}

    def call(self, name, *args, **kwargs):
        assert name == "task_description"
        return ["vector instruction"] * self.num_envs

    def step(self, actions):
        assert actions.shape == (self.num_envs, 14)
        assert np.all(actions[self.done] == 0)
        stepping = ~self.done
        self.steps[stepping] += 1
        terminated_now = np.asarray(
            [
                stepping[index]
                and target is not None
                and self.steps[index] >= target
                for index, target in enumerate(self.success_at)
            ],
            dtype=bool,
        )
        truncated_now = stepping & (self.steps >= self.step_limit) & ~terminated_now
        self.success |= terminated_now
        self.done |= terminated_now | truncated_now
        terminated = self.done & self.success
        truncated = self.done & ~self.success
        return (
            vector_observation(self.num_envs),
            terminated.astype(np.float32),
            terminated,
            truncated,
            {"is_success": self.success.copy()},
        )

    def close(self):
        self.close_count += 1


def episode_specs(count: int) -> list[EpisodeSpec]:
    return [
        EpisodeSpec(
            seed=1000 + index,
            episode_index=index,
            inference_seed=2000 + index,
        )
        for index in range(count)
    ]


def test_vector_batch_tracks_lanes_independently() -> None:
    environment = FakeVectorEnvironment(success_at=[1, None], step_limit=3)
    policy = FakeBatchedPolicy()

    results = run_vector_batch(
        env=environment,
        policy=policy,
        specs=episode_specs(2),
        protocol="protocol",
        task="fake",
        split="reproduction",
        step_limit=3,
        execution_horizon=2,
        noise_mode="explicit_numpy",
    )

    assert [result.status for result in results] == ["completed", "completed"]
    assert [result.success for result in results] == [True, False]
    assert [result.simulator_steps for result in results] == [1, 3]
    assert [result.policy_decisions for result in results] == [1, 2]
    assert [result.instruction for result in results] == [
        "vector instruction",
        "vector instruction",
    ]
    assert environment.reset_calls == [
        ([1000, 1001], {"lerobot_new_rollout": True})
    ]
    assert policy.resets == 1

    expected_noise = np.stack(
        [
            np.random.default_rng(spec.inference_seed).standard_normal(
                (policy.action_chunk_size, policy.noise_dim),
                dtype=np.float32,
            )
            for spec in episode_specs(2)
        ]
    )
    np.testing.assert_array_equal(policy.noises[0], expected_noise)


def test_vector_runner_reuses_workers_and_handles_partial_batch() -> None:
    created: list[FakeVectorEnvironment] = []
    recorded_seeds: list[int] = []
    timings: list[dict] = []

    def make_env(num_envs: int) -> FakeVectorEnvironment:
        environment = FakeVectorEnvironment(
            success_at=[1] * num_envs,
            step_limit=2,
        )
        created.append(environment)
        return environment

    results = run_vector_episodes(
        make_env=make_env,
        policy=FakeBatchedPolicy(),
        specs=episode_specs(5),
        num_envs=2,
        protocol="protocol",
        task="fake",
        split="reproduction",
        step_limit=2,
        execution_horizon=2,
        noise_mode="policy_rng",
        on_result=lambda result: recorded_seeds.append(result.seed),
        timing_callback=timings.append,
    )

    assert [environment.num_envs for environment in created] == [2, 1]
    assert [len(environment.reset_calls) for environment in created] == [2, 1]
    assert [environment.close_count for environment in created] == [1, 1]
    assert [result.seed for result in results] == [1000, 1001, 1002, 1003, 1004]
    assert recorded_seeds == [1000, 1001, 1002, 1003, 1004]
    assert [timing["num_envs"] for timing in timings] == [2, 2, 1]
    assert [timing["lane_steps"] for timing in timings] == [2, 2, 1]
    assert all(timing["policy_calls"] == 1 for timing in timings)
    assert all(timing["vector_step_calls"] == 1 for timing in timings)
    assert all(result.status == "completed" and result.success for result in results)


class UnstableSeedVectorEnvironment(FakeVectorEnvironment):
    """Rejects a fixed set of seeds at reset the way RoboTwin's physics check does."""

    def __init__(self, *, unstable_seeds: set[int], **kwargs):
        super().__init__(**kwargs)
        self.unstable_seeds = unstable_seeds

    def reset(self, *, seed, options=None):
        for value in seed:
            if value in self.unstable_seeds:
                raise RuntimeError(
                    f"Objects is unstable in seed({value}), unstable objects: 001_bottle"
                )
        return super().reset(seed=seed, options=options)


class MultiWorkerUnstableVectorEnvironment(FakeVectorEnvironment):
    """Emits Gymnasium-style worker warnings before raising the last error."""

    def __init__(self, *, unstable_seeds: set[int], **kwargs):
        super().__init__(**kwargs)
        self.unstable_seeds = unstable_seeds

    def reset(self, *, seed, options=None):
        unstable = [value for value in seed if value in self.unstable_seeds]
        if unstable:
            for value in unstable[:-1]:
                warnings.warn(
                    f"Worker failed: Objects is unstable in seed({value})",
                    stacklevel=2,
                )
            raise RuntimeError(
                f"Objects is unstable in seed({unstable[-1]})"
            )
        return super().reset(seed=seed, options=options)


def test_unstable_reset_seeds_extracts_only_physics_failures() -> None:
    error = "Objects is unstable in seed(9000002), unstable objects: 001_bottle"
    assert unstable_reset_seeds(error) == frozenset({9000002})
    assert unstable_reset_seeds(None) == frozenset()
    assert unstable_reset_seeds("AttributeError: no attribute 'arm_tag'") == frozenset()


@pytest.mark.parametrize(("reserved", "replacement"), [((), 1002), ((1002, 1003), 1004)])
def test_vector_runner_reseeds_unstable_scenes_and_keeps_seeds_unique(reserved, replacement) -> None:
    created: list[UnstableSeedVectorEnvironment] = []

    def make_env(num_envs: int) -> UnstableSeedVectorEnvironment:
        environment = UnstableSeedVectorEnvironment(
            unstable_seeds={1001},
            success_at=[1] * num_envs,
            step_limit=2,
        )
        created.append(environment)
        return environment

    results = run_vector_episodes(
        make_env=make_env,
        policy=FakeBatchedPolicy(),
        specs=episode_specs(2),
        reserved_scene_seeds=reserved,
        num_envs=2,
        protocol="protocol",
        task="fake",
        split="reproduction",
        step_limit=2,
        execution_horizon=2,
        noise_mode="policy_rng",
    )

    # The unsettleable lane advances past the whole reserved range; the stable
    # lane keeps its original scene, and both episodes end up usable.
    assert [result.status for result in results] == ["completed", "completed"]
    assert [result.seed for result in results] == [1000, replacement]
    assert [result.episode_index for result in results] == [0, 1]
    # First env died on the failed reset and had to be replaced.
    assert len(created) == 2
    assert created[0].close_count == 1


def test_vector_runner_reseeds_all_unstable_workers_in_one_round() -> None:
    created: list[MultiWorkerUnstableVectorEnvironment] = []

    def make_env(num_envs: int) -> MultiWorkerUnstableVectorEnvironment:
        environment = MultiWorkerUnstableVectorEnvironment(
            unstable_seeds={1000, 1001},
            success_at=[1] * num_envs,
            step_limit=2,
        )
        created.append(environment)
        return environment

    results = run_vector_episodes(
        make_env=make_env,
        policy=FakeBatchedPolicy(),
        specs=episode_specs(2),
        num_envs=2,
        protocol="protocol",
        task="fake",
        split="reproduction",
        step_limit=2,
        execution_horizon=2,
        noise_mode="policy_rng",
    )

    assert [result.status for result in results] == [
        "completed",
        "completed",
    ]
    assert [result.seed for result in results] == [1002, 1003]
    # Both worker failures were extracted from one reset, so one fresh env is enough.
    assert len(created) == 2


def test_vector_runner_retries_when_failed_worker_close_raises() -> None:
    created: list[UnstableSeedVectorEnvironment] = []

    class DeadPipeVectorEnvironment(UnstableSeedVectorEnvironment):
        def close(self):
            self.close_count += 1
            raise EOFError

    def make_env(num_envs: int) -> DeadPipeVectorEnvironment:
        environment = DeadPipeVectorEnvironment(
            unstable_seeds={1001},
            success_at=[1] * num_envs,
            step_limit=2,
        )
        created.append(environment)
        return environment

    results = run_vector_episodes(
        make_env=make_env,
        policy=FakeBatchedPolicy(),
        specs=episode_specs(2),
        num_envs=2,
        protocol="protocol",
        task="fake",
        split="reproduction",
        step_limit=2,
        execution_horizon=2,
        noise_mode="policy_rng",
    )

    assert [result.status for result in results] == [
        "completed",
        "completed",
    ]
    assert [result.seed for result in results] == [1000, 1002]
    assert len(created) == 2
    assert [environment.close_count for environment in created] == [1, 1]


def test_vector_runner_does_not_retry_non_physics_failures() -> None:
    created: list[FakeVectorEnvironment] = []

    class BrokenVectorEnvironment(FakeVectorEnvironment):
        def reset(self, *, seed, options=None):
            raise AttributeError("'place_object_scale' object has no attribute 'arm_tag'")

    def make_env(num_envs: int) -> FakeVectorEnvironment:
        environment = BrokenVectorEnvironment(
            success_at=[1] * num_envs,
            step_limit=2,
        )
        created.append(environment)
        return environment

    results = run_vector_episodes(
        make_env=make_env,
        policy=FakeBatchedPolicy(),
        specs=episode_specs(2),
        num_envs=2,
        protocol="protocol",
        task="fake",
        split="reproduction",
        step_limit=2,
        execution_horizon=2,
        noise_mode="policy_rng",
    )

    assert [result.status for result in results] == ["error", "error"]
    assert [result.seed for result in results] == [1000, 1001]
    # A deterministic bug must not burn the reseed budget.
    assert len(created) == 1


def test_vector_runner_default_handles_long_unstable_streak() -> None:
    created: list[MultiWorkerUnstableVectorEnvironment] = []

    def make_env(num_envs: int) -> MultiWorkerUnstableVectorEnvironment:
        environment = MultiWorkerUnstableVectorEnvironment(
            # The first nine two-lane attempts fail. The old default budget of
            # eight reseeds would return errors instead of reaching 1018/1019.
            unstable_seeds=set(range(1000, 1018)),
            success_at=[1] * num_envs,
            step_limit=2,
        )
        created.append(environment)
        return environment

    results = run_vector_episodes(
        make_env=make_env,
        policy=FakeBatchedPolicy(),
        specs=episode_specs(2),
        num_envs=2,
        protocol="protocol",
        task="fake",
        split="reproduction",
        step_limit=2,
        execution_horizon=2,
        noise_mode="policy_rng",
    )

    assert [result.status for result in results] == [
        "completed",
        "completed",
    ]
    assert [result.seed for result in results] == [1018, 1019]
    assert len(created) == 10


def test_vector_runner_bounds_unstable_reseed_attempts() -> None:
    created: list[UnstableSeedVectorEnvironment] = []

    def make_env(num_envs: int) -> UnstableSeedVectorEnvironment:
        # Every seed is unsettleable, so no advance can ever succeed.
        environment = UnstableSeedVectorEnvironment(
            unstable_seeds=set(range(1000, 2000)),
            success_at=[1] * num_envs,
            step_limit=2,
        )
        created.append(environment)
        return environment

    results = run_vector_episodes(
        make_env=make_env,
        policy=FakeBatchedPolicy(),
        specs=episode_specs(2),
        num_envs=2,
        protocol="protocol",
        task="fake",
        split="reproduction",
        step_limit=2,
        execution_horizon=2,
        noise_mode="policy_rng",
        max_unstable_reseeds=3,
    )

    assert [result.status for result in results] == ["error", "error"]
    # One initial attempt plus exactly the reseed budget.
    assert len(created) == 4
