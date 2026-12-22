from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
from anchorq.loggers.step_tracker import (
    GRADIENT_STEP_KEY,
    TOTAL_CHUNK_STEPS_KEY,
    TOTAL_ENV_STEPS_KEY,
)

from robotwin_benchmark.wandb_logging import (
    DEFAULT_WANDB_PROJECT,
    ROBOTWIN_DIAGNOSTIC_FREQUENCY,
    _libero_style_config,
    create_wandb_run,
)


class _FakeConfig(dict):
    def __init__(self):
        super().__init__()
        self.allow_val_change = None

    def update(self, value, *, allow_val_change=False):
        self.allow_val_change = allow_val_change
        super().update(value)


class _FakeRun:
    def __init__(self):
        self.id = "fake-id"
        self.url = "https://wandb.example.com/fake"
        self.defined = []
        self.logged = []
        self.summary = {}
        self.config = _FakeConfig()
        self.exit_code = None

    def define_metric(self, *args, **kwargs):
        self.defined.append((args, kwargs))

    def log(self, payload):
        self.logged.append(payload)

    def finish(self, *, exit_code=0):
        self.exit_code = exit_code


class _FakeCommError(Exception):
    pass


def test_wandb_logging_is_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("ROBOTWIN_WANDB_ENABLED", raising=False)

    run = create_wandb_run(
        run_name="test",
        task="handover_block",
        output_dir=tmp_path,
        config={},
        transition_budget=64,
        rollout_backend="robotwin_native",
        num_envs=4,
    )

    assert run.metadata == {"enabled": False}
    assert not (tmp_path / "wandb.json").exists()


def test_wandb_defaults_to_the_public_project_without_an_entity(
    monkeypatch,
    tmp_path,
):
    fake_run = _FakeRun()
    init_kwargs = {}

    def init(**kwargs):
        init_kwargs.update(kwargs)
        return fake_run

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=init, Video=lambda *args, **kwargs: None),
    )
    monkeypatch.setenv("ROBOTWIN_WANDB_ENABLED", "1")
    monkeypatch.setenv("ROBOTWIN_WANDB_DIR", str(tmp_path / "wandb"))
    for name in (
        "ROBOTWIN_WANDB_PROJECT",
        "ROBOTWIN_WANDB_ENTITY",
        "WANDB_ENTITY",
        "ROBOTWIN_WANDB_GROUP",
        "ROBOTWIN_WANDB_RUN_ID",
        "ROBOTWIN_WANDB_RUN_NAME",
    ):
        monkeypatch.delenv(name, raising=False)

    run = create_wandb_run(
        run_name="defaults",
        task="handover_block",
        output_dir=tmp_path,
        config={},
        transition_budget=64,
        rollout_backend="robotwin_native",
        num_envs=4,
    )
    run.finish(summary={"status": "completed"})

    assert init_kwargs["project"] == DEFAULT_WANDB_PROJECT == "anchorq-robotwin"
    assert "entity" not in init_kwargs
    assert init_kwargs["name"] == "defaults"
    assert fake_run.config["env"]["task_id"] == "handover_block"


def test_wandb_config_accepts_dsrl_algorithm_identity():
    config = _libero_style_config(
        task="handover_block",
        config={"seed": 0, "algorithm": {"gaussian_kl_reg": 0.1}},
        transition_budget=10000,
        rollout_backend="robotwin_native",
        num_envs=8,
        algorithm_name="sac",
    )

    assert config["alg"]["online_alg_name"] == "sac"
    assert config["online_algorithm"]["gaussian_kl_reg"] == pytest.approx(0.1)
    assert (
        config["robotwin"]["wandb_diagnostic_frequency"]
        == ROBOTWIN_DIAGNOSTIC_FREQUENCY
    )


def test_wandb_logging_matches_libero_contract_and_writes_descriptor(
    monkeypatch,
    tmp_path,
):
    fake_run = _FakeRun()
    init_kwargs = {}
    video_calls = []

    def init(**kwargs):
        init_kwargs.update(kwargs)
        return fake_run

    def video(path, **kwargs):
        value = {"path": path, **kwargs}
        video_calls.append(value)
        return value

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=init, Video=video),
    )
    monkeypatch.setenv("ROBOTWIN_WANDB_ENABLED", "1")
    monkeypatch.setenv("ROBOTWIN_WANDB_PROJECT", "robotwin-tests")
    monkeypatch.setenv("ROBOTWIN_WANDB_GROUP", "robotwin-test")
    monkeypatch.setenv("ROBOTWIN_WANDB_RUN_ID", "stable-id")
    monkeypatch.setenv("ROBOTWIN_WANDB_RUN_NAME", "robotwin-run")
    monkeypatch.setenv("ROBOTWIN_WANDB_TAGS", "robotwin, smoke")
    monkeypatch.setenv("WANDB_ENTITY", "example-entity")
    monkeypatch.setenv("WANDB_BASE_URL", "https://wandb.example.com")

    run = create_wandb_run(
        run_name="fallback-name",
        task="handover_block",
        output_dir=tmp_path,
        config={
            "seed": 0,
            "evaluation": {
                "frequency": 2000,
                "num_episodes": 25,
            },
            "algorithm": {
                "learning_starts": 1000,
                "updates_per_step": 10,
            },
        },
        transition_budget=64,
        rollout_backend="robotwin_native",
        num_envs=4,
    )
    run.set_step_counts(total_env_steps=600, total_chunk_steps=12)
    run.step_tracker.gradient_step = 7
    assert run.logger is not None
    run.logger.log(
        {
            "critic_loss": 0.25,
        },
        prefix="online/policy",
    )
    assert run.log_robotwin_diagnostics(
        perf={
            "transitions_per_second": 1.5,
            "not_scalar": "skip",
            "not_finite": float("nan"),
        },
        rollout={"epsilon": 0.5},
    )
    run.log(
        {
            "success_rate": 0.5,
            "num_eval_episodes": 25,
        },
        prefix="eval",
    )
    video_path = tmp_path / "evaluation.mp4"
    video_path.touch()
    run.log_video_file(video_path, fps=10)
    run.finish(summary={"status": "completed", "successes": 1})

    assert init_kwargs["project"] == "robotwin-tests"
    assert init_kwargs["entity"] == "example-entity"
    assert init_kwargs["group"] == "robotwin-test"
    assert init_kwargs["id"] == "stable-id"
    assert init_kwargs["resume"] == "allow"
    assert init_kwargs["name"] == "robotwin-run"
    assert "tags" not in init_kwargs
    assert fake_run.defined == [
        ((GRADIENT_STEP_KEY,), {}),
        ((TOTAL_ENV_STEPS_KEY,), {}),
        ((TOTAL_CHUNK_STEPS_KEY,), {}),
        (("*",), {"step_metric": GRADIENT_STEP_KEY}),
        (("train/ep_avg_reward",), {"step_metric": TOTAL_CHUNK_STEPS_KEY}),
        (("train/ep_min_reward",), {"step_metric": TOTAL_CHUNK_STEPS_KEY}),
        (("train/ep_max_reward",), {"step_metric": TOTAL_CHUNK_STEPS_KEY}),
        (("train/success_rate",), {"step_metric": TOTAL_CHUNK_STEPS_KEY}),
        (
            ("train/ep_overall_success_rate",),
            {"step_metric": TOTAL_CHUNK_STEPS_KEY},
        ),
        (("train/ep_overall_reward",), {"step_metric": TOTAL_CHUNK_STEPS_KEY}),
        (("train/num_episodes",), {"step_metric": TOTAL_CHUNK_STEPS_KEY}),
        (("eval/avg_reward",), {"step_metric": TOTAL_CHUNK_STEPS_KEY}),
        (("eval/std_reward",), {"step_metric": TOTAL_CHUNK_STEPS_KEY}),
        (("eval/min_reward",), {"step_metric": TOTAL_CHUNK_STEPS_KEY}),
        (("eval/max_reward",), {"step_metric": TOTAL_CHUNK_STEPS_KEY}),
        (("eval/avg_steps",), {"step_metric": TOTAL_CHUNK_STEPS_KEY}),
        (("eval/success_rate",), {"step_metric": TOTAL_CHUNK_STEPS_KEY}),
        (("eval/num_eval_episodes",), {"step_metric": TOTAL_CHUNK_STEPS_KEY}),
    ]
    assert fake_run.config["env"]["task_id"] == "handover_block"
    assert fake_run.config["training"] == {
        "seed": 0,
        "num_envs": 4,
        "vector_backend": "robotwin_native",
        "num_rollouts": 64,
    }
    assert fake_run.config["alg"]["online_alg_name"] == "frs_candidate_q"
    assert fake_run.config["online_algorithm"]["updates_per_step"] == 10
    assert fake_run.config["eval"] == {
        "frequency": 2000,
        "num_episodes": 25,
    }
    assert fake_run.config.allow_val_change
    assert fake_run.logged == [
        {
            "online/policy/critic_loss": 0.25,
            GRADIENT_STEP_KEY: 7,
            TOTAL_ENV_STEPS_KEY: 600,
            TOTAL_CHUNK_STEPS_KEY: 12,
        },
        {
            "robotwin/perf/transitions_per_second": 1.5,
            "robotwin/rollout/epsilon": 0.5,
            GRADIENT_STEP_KEY: 7,
            TOTAL_ENV_STEPS_KEY: 600,
            TOTAL_CHUNK_STEPS_KEY: 12,
        },
        {
            "eval/success_rate": 0.5,
            "eval/num_eval_episodes": 25,
            GRADIENT_STEP_KEY: 7,
            TOTAL_ENV_STEPS_KEY: 600,
            TOTAL_CHUNK_STEPS_KEY: 12,
        },
        {
            "eval/eval_video": {
                "path": str(video_path),
                "fps": 10,
                "format": "mp4",
            },
            GRADIENT_STEP_KEY: 7,
            TOTAL_ENV_STEPS_KEY: 600,
            TOTAL_CHUNK_STEPS_KEY: 12,
        },
    ]
    assert video_calls == [
        {
            "path": str(video_path),
            "fps": 10,
            "format": "mp4",
        }
    ]
    assert fake_run.summary["successes"] == 1
    assert fake_run.exit_code == 0
    descriptor = json.loads((tmp_path / "wandb.json").read_text())
    assert descriptor["run_id"] == "fake-id"
    assert descriptor["run_url"] == "https://wandb.example.com/fake"
    assert descriptor["tags"] == []
    assert (
        descriptor["robotwin_diagnostic_frequency"]
        == ROBOTWIN_DIAGNOSTIC_FREQUENCY
    )
    assert descriptor["step_contract"] == {
        "default": GRADIENT_STEP_KEY,
        "environment": TOTAL_ENV_STEPS_KEY,
        "chunk": TOTAL_CHUNK_STEPS_KEY,
        "episode_metrics": TOTAL_CHUNK_STEPS_KEY,
        "evaluation_metrics": TOTAL_CHUNK_STEPS_KEY,
    }
    assert descriptor["status"] == "completed"


def test_robotwin_diagnostics_are_combined_and_sparse(monkeypatch, tmp_path):
    fake_run = _FakeRun()

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(
            init=lambda **_kwargs: fake_run,
            Video=lambda *args, **kwargs: None,
        ),
    )
    monkeypatch.setenv("ROBOTWIN_WANDB_ENABLED", "1")

    run = create_wandb_run(
        run_name="sparse-test",
        task="handover_block",
        output_dir=tmp_path,
        config={},
        transition_budget=5000,
        rollout_backend="robotwin_native",
        num_envs=4,
    )

    run.set_step_counts(total_env_steps=200, total_chunk_steps=4)
    assert run.log_robotwin_diagnostics(
        perf={"transitions_per_second": 2.0},
        rollout={"epsilon": 1.0},
    )
    run.set_step_counts(total_env_steps=50000, total_chunk_steps=1000)
    assert not run.log_robotwin_diagnostics(
        perf={"transitions_per_second": 3.0},
        rollout={"epsilon": 0.5},
    )
    run.set_step_counts(total_env_steps=100000, total_chunk_steps=2000)
    assert run.log_robotwin_diagnostics(
        perf={"transitions_per_second": 4.0},
        rollout={"epsilon": 0.05},
    )

    assert len(fake_run.logged) == 2
    assert fake_run.logged[0]["robotwin/perf/transitions_per_second"] == 2.0
    assert fake_run.logged[0]["robotwin/rollout/epsilon"] == 1.0
    assert fake_run.logged[0][TOTAL_CHUNK_STEPS_KEY] == 4
    assert fake_run.logged[1]["robotwin/perf/transitions_per_second"] == 4.0
    assert fake_run.logged[1]["robotwin/rollout/epsilon"] == 0.05
    assert fake_run.logged[1][TOTAL_CHUNK_STEPS_KEY] == 2000


def test_wandb_init_retries_a_missing_run_with_a_fresh_id(
    monkeypatch,
    tmp_path,
):
    fake_run = _FakeRun()
    init_calls = []
    finish_calls = []

    def init(**kwargs):
        init_calls.append(dict(kwargs))
        if len(init_calls) == 1:
            raise _FakeCommError(
                "run stable-id not found while updating run"
            )
        return fake_run

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(
            init=init,
            Video=lambda *args, **kwargs: None,
            finish=lambda **kwargs: finish_calls.append(kwargs),
            errors=SimpleNamespace(CommError=_FakeCommError),
        ),
    )
    monkeypatch.setenv("ROBOTWIN_WANDB_ENABLED", "1")
    monkeypatch.setenv("ROBOTWIN_WANDB_RUN_ID", "stable-id")
    monkeypatch.setenv("ROBOTWIN_WANDB_INIT_RETRY_SECONDS", "0")

    run = create_wandb_run(
        run_name="retry-test",
        task="handover_block",
        output_dir=tmp_path,
        config={},
        transition_budget=64,
        rollout_backend="robotwin_native",
        num_envs=4,
    )

    assert run.logger is not None
    assert [call["id"] for call in init_calls] == [
        "stable-id",
        "stable-id-r1",
    ]
    assert finish_calls == [{"exit_code": 1}]
