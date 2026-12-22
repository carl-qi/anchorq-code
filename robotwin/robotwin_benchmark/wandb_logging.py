"""LIBERO-compatible Weights & Biases telemetry for RoboTwin RL.

The JSONL files in each run's output directory remain the durable benchmark
artifacts; W&B is optional and off unless ``ROBOTWIN_WANDB_ENABLED=1``. When
enabled, this module uses the same metric namespaces and three-counter step
contract as the LIBERO ``WandbLogger`` without importing its torch-dependent
logging wrapper.

Environment variables: ``ROBOTWIN_WANDB_PROJECT`` (default
``anchorq-robotwin``), ``ROBOTWIN_WANDB_ENTITY`` (or ``WANDB_ENTITY``),
``ROBOTWIN_WANDB_GROUP``, ``ROBOTWIN_WANDB_RUN_NAME``, ``ROBOTWIN_WANDB_RUN_ID``
and ``ROBOTWIN_WANDB_DIR``. Credentials and the server come from the standard
``WANDB_API_KEY`` / ``WANDB_BASE_URL`` variables.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from anchorq.loggers.step_tracker import (
    GRADIENT_STEP_KEY,
    TOTAL_CHUNK_STEPS_KEY,
    TOTAL_ENV_STEPS_KEY,
    StepTracker,
)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_WANDB_MISSING_RUN_ERROR = "not found while updating run"
ROBOTWIN_DIAGNOSTIC_FREQUENCY = 2_000
DEFAULT_WANDB_PROJECT = "anchorq-robotwin"


def _enabled() -> bool:
    return os.environ.get("ROBOTWIN_WANDB_ENABLED", "").strip().lower() in _TRUE_VALUES


def _safe_path_component(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")
    return result or "robotwin-run"


def _scalar(value: Any) -> int | float | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    try:
        item = value.item()
    except (AttributeError, ValueError):
        return None
    if isinstance(item, bool):
        return int(item)
    if isinstance(item, int):
        return item
    if isinstance(item, float) and math.isfinite(item):
        return item
    return None


def _init_wandb_run(
    wandb: Any,
    init_kwargs: Mapping[str, Any],
) -> Any:
    """Retry ``wandb.init`` when the server has not yet registered an explicit run ID.

    Creating a run with a fixed ``id`` can transiently fail with "not found
    while updating run". Each retry uses a suffixed ID and backs off.
    """
    attempts = max(
        1,
        int(os.environ.get("ROBOTWIN_WANDB_INIT_ATTEMPTS", "4")),
    )
    retry_seconds = max(
        0.0,
        float(os.environ.get("ROBOTWIN_WANDB_INIT_RETRY_SECONDS", "10")),
    )
    current_kwargs = dict(init_kwargs)
    original_run_id = current_kwargs.get("id")

    for attempt in range(1, attempts + 1):
        try:
            return wandb.init(**current_kwargs)
        except Exception as exc:
            comm_error = getattr(
                getattr(wandb, "errors", None),
                "CommError",
                None,
            )
            retryable = (
                comm_error is not None
                and isinstance(exc, comm_error)
                and _WANDB_MISSING_RUN_ERROR in str(exc).lower()
            )
            if not retryable or attempt >= attempts:
                raise

            finish = getattr(wandb, "finish", None)
            if callable(finish):
                try:
                    finish(exit_code=1)
                except Exception:
                    pass

            if original_run_id:
                current_kwargs["id"] = f"{original_run_id}-r{attempt}"
                current_kwargs["resume"] = "allow"
            jitter = 0.0
            if retry_seconds and original_run_id:
                jitter = sum(map(ord, str(original_run_id))) % 7
            wait_seconds = retry_seconds * attempt + jitter
            retry_run_id = current_kwargs.get("id")
            print(
                "[wandb-init-retry] "
                f"attempt={attempt + 1}/{attempts} "
                f"wait_seconds={wait_seconds:.1f} "
                f"run_id={retry_run_id}",
                flush=True,
            )
            time.sleep(wait_seconds)

    raise AssertionError("unreachable")


def _libero_style_config(
    *,
    task: str,
    config: Mapping[str, Any],
    transition_budget: int,
    rollout_backend: str,
    num_envs: int,
    algorithm_name: str,
) -> dict[str, Any]:
    """Expose the fields consumed by the LIBERO suite tooling."""
    robotwin_config = dict(config)
    robotwin_config["wandb_diagnostic_frequency"] = (
        ROBOTWIN_DIAGNOSTIC_FREQUENCY
    )
    algorithm = robotwin_config.get("algorithm", {})
    if not isinstance(algorithm, Mapping):
        algorithm = {}
    evaluation = robotwin_config.get("evaluation", {})
    if not isinstance(evaluation, Mapping):
        evaluation = {}
    return {
        "env": {
            "env_name": "robotwin_2",
            "task_id": task,
            "use_gt_rewards": True,
        },
        "training": {
            "seed": robotwin_config.get("seed"),
            "num_envs": int(num_envs),
            "vector_backend": rollout_backend,
            "num_rollouts": int(transition_budget),
        },
        "alg": {
            "online_alg_name": algorithm_name,
        },
        "online_algorithm": dict(algorithm),
        "eval": dict(evaluation),
        "robotwin": robotwin_config,
    }


class _LiberoCompatibleLogger:
    """Subset of ``WandbLogger`` used by the benchmark RL loops."""

    def __init__(
        self,
        *,
        run_name: str,
        project: str,
        entity: str | None,
        group: str | None,
        run_id: str | None,
        log_dir: Path,
    ) -> None:
        wandb = importlib.import_module("wandb")
        init_kwargs: dict[str, Any] = {
            "project": project,
            "name": run_name,
            "group": group,
            "job_type": "train",
            "dir": str(log_dir),
        }
        if entity:
            init_kwargs["entity"] = entity
        if run_id:
            init_kwargs["id"] = run_id
            init_kwargs["resume"] = "allow"

        self._wandb = wandb
        self.run = _init_wandb_run(wandb, init_kwargs)
        self.step_tracker: StepTracker | None = None
        self.run.define_metric(GRADIENT_STEP_KEY)
        self.run.define_metric(TOTAL_ENV_STEPS_KEY)
        self.run.define_metric(TOTAL_CHUNK_STEPS_KEY)
        self.run.define_metric("*", step_metric=GRADIENT_STEP_KEY)
        for metric in (
            "train/ep_avg_reward",
            "train/ep_min_reward",
            "train/ep_max_reward",
            "train/success_rate",
            "train/ep_overall_success_rate",
            "train/ep_overall_reward",
            "train/num_episodes",
            "eval/avg_reward",
            "eval/std_reward",
            "eval/min_reward",
            "eval/max_reward",
            "eval/avg_steps",
            "eval/success_rate",
            "eval/num_eval_episodes",
        ):
            self.run.define_metric(
                metric,
                step_metric=TOTAL_CHUNK_STEPS_KEY,
            )

    @property
    def run_id(self) -> str | None:
        return getattr(self.run, "id", None)

    @property
    def run_url(self) -> str | None:
        return getattr(self.run, "url", None)

    def set_step_tracker(self, tracker: StepTracker) -> None:
        self.step_tracker = tracker

    def _snapshot(self) -> dict[str, int]:
        if self.step_tracker is None:
            return {}
        return self.step_tracker.snapshot()

    def log(
        self,
        dictionary: Mapping[str, Any],
        step: int | None = None,
        prefix: str | None = None,
        **kwargs: Any,
    ) -> None:
        del step
        payload = {
            f"{prefix}/{key}" if prefix else str(key): value
            for key, value in dictionary.items()
        }
        payload.update(self._snapshot())
        self.run.log(payload, **kwargs)

    def log_dict(
        self,
        dictionary: Mapping[str, Any],
        step: int | None = None,
        prefix: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.log(dictionary, step=step, prefix=prefix, **kwargs)

    def log_hparams(self, config: Mapping[str, Any]) -> None:
        self.run.config.update(dict(config), allow_val_change=True)

    def log_video_file(
        self,
        *,
        name: str,
        path: Path,
        prefix: str,
        fps: int,
    ) -> None:
        payload = {
            f"{prefix}/{name}": self._wandb.Video(
                str(path),
                fps=fps,
                format="mp4",
            ),
            **self._snapshot(),
        }
        self.run.log(payload)

    def finish(self, *, exit_code: int = 0) -> None:
        self.run.finish(exit_code=exit_code)


class WandbRun:
    """Optional W&B run with LIBERO's logger and step-counter semantics."""

    def __init__(
        self,
        *,
        run_name: str,
        task: str,
        output_dir: Path,
        config: Mapping[str, Any],
        transition_budget: int,
        rollout_backend: str,
        num_envs: int,
        algorithm_name: str,
    ) -> None:
        self.logger: _LiberoCompatibleLogger | None = None
        self.step_tracker = StepTracker()
        self._robotwin_diagnostics_logged = False
        self._next_robotwin_diagnostic_step = ROBOTWIN_DIAGNOSTIC_FREQUENCY
        self._descriptor_path = output_dir / "wandb.json"
        self.metadata: dict[str, Any] = {"enabled": False}
        if not _enabled():
            return

        project = os.environ.get(
            "ROBOTWIN_WANDB_PROJECT", DEFAULT_WANDB_PROJECT
        ).strip()
        entity = (
            os.environ.get("ROBOTWIN_WANDB_ENTITY")
            or os.environ.get("WANDB_ENTITY")
            or None
        )
        group = os.environ.get("ROBOTWIN_WANDB_GROUP") or None
        run_id = os.environ.get("ROBOTWIN_WANDB_RUN_ID") or None
        effective_name = os.environ.get("ROBOTWIN_WANDB_RUN_NAME") or run_name
        if not project:
            raise RuntimeError("ROBOTWIN_WANDB_PROJECT cannot be empty")

        log_root = Path(
            os.environ.get("ROBOTWIN_WANDB_DIR", "/tmp/robotwin-wandb")
        )
        log_dir = log_root / _safe_path_component(effective_name)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.logger = _LiberoCompatibleLogger(
            run_name=effective_name,
            project=project,
            entity=entity,
            group=group,
            run_id=run_id,
            log_dir=log_dir,
        )
        self.logger.set_step_tracker(self.step_tracker)
        self.logger.log_hparams(
            _libero_style_config(
                task=task,
                config=config,
                transition_budget=transition_budget,
                rollout_backend=rollout_backend,
                num_envs=num_envs,
                algorithm_name=algorithm_name,
            )
        )
        self.metadata = {
            "enabled": True,
            "base_url": os.environ.get("WANDB_BASE_URL"),
            "entity": entity,
            "project": project,
            "group": group,
            "run_id": self.logger.run_id or run_id,
            "run_name": effective_name,
            "run_url": self.logger.run_url,
            "tags": [],
            "robotwin_diagnostic_frequency": (
                ROBOTWIN_DIAGNOSTIC_FREQUENCY
            ),
            "step_contract": {
                "default": GRADIENT_STEP_KEY,
                "environment": TOTAL_ENV_STEPS_KEY,
                "chunk": TOTAL_CHUNK_STEPS_KEY,
                "episode_metrics": TOTAL_CHUNK_STEPS_KEY,
                "evaluation_metrics": TOTAL_CHUNK_STEPS_KEY,
            },
            "started_at": datetime.now(UTC).isoformat(),
        }
        self._write_descriptor()

    def _write_descriptor(self) -> None:
        self._descriptor_path.write_text(
            json.dumps(self.metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def set_step_counts(
        self,
        *,
        total_env_steps: int,
        total_chunk_steps: int,
    ) -> None:
        self.step_tracker.total_env_steps = int(total_env_steps)
        self.step_tracker.total_chunk_steps = int(total_chunk_steps)

    def log(self, record: Mapping[str, Any], *, prefix: str) -> None:
        if self.logger is None:
            return
        payload: dict[str, int | float] = {}
        for key, value in record.items():
            scalar = _scalar(value)
            if scalar is not None:
                payload[str(key)] = scalar
        if payload:
            self.logger.log(payload, prefix=prefix)

    def log_robotwin_diagnostics(
        self,
        *,
        perf: Mapping[str, Any],
        rollout: Mapping[str, Any],
    ) -> bool:
        """Log one compact RoboTwin health row at a sparse transition cadence."""
        if self.logger is None:
            return False
        current_step = int(self.step_tracker.total_chunk_steps)
        if (
            self._robotwin_diagnostics_logged
            and current_step < self._next_robotwin_diagnostic_step
        ):
            return False

        payload: dict[str, int | float] = {}
        for section, record in (("perf", perf), ("rollout", rollout)):
            for key, value in record.items():
                scalar = _scalar(value)
                if scalar is not None:
                    payload[f"robotwin/{section}/{key}"] = scalar
        if not payload:
            return False

        self.logger.log(payload)
        self._robotwin_diagnostics_logged = True
        while self._next_robotwin_diagnostic_step <= current_step:
            self._next_robotwin_diagnostic_step += (
                ROBOTWIN_DIAGNOSTIC_FREQUENCY
            )
        return True

    def log_video_file(
        self,
        path: str | Path,
        *,
        name: str = "eval_video",
        prefix: str = "eval",
        fps: int = 10,
    ) -> None:
        if self.logger is None:
            return
        video_path = Path(path)
        if not video_path.is_file():
            raise FileNotFoundError(f"W&B video does not exist: {video_path}")
        self.logger.log_video_file(
            name=name,
            path=video_path,
            prefix=prefix,
            fps=fps,
        )

    def finish(
        self,
        *,
        summary: Mapping[str, Any],
        exit_code: int = 0,
    ) -> None:
        if self.logger is None:
            return
        self.logger.run.summary.update(
            {
                str(key): value
                for key, value in summary.items()
                if isinstance(value, (bool, int, float, str)) or value is None
            }
        )
        self.logger.finish(exit_code=exit_code)
        self.metadata.update(
            {
                "finished_at": datetime.now(UTC).isoformat(),
                "status": "completed" if exit_code == 0 else "failed",
            }
        )
        self._write_descriptor()


def create_wandb_run(
    *,
    run_name: str,
    task: str,
    output_dir: str | Path,
    config: Mapping[str, Any],
    transition_budget: int,
    rollout_backend: str,
    num_envs: int,
    algorithm_name: str = "frs_candidate_q",
) -> WandbRun:
    return WandbRun(
        run_name=run_name,
        task=task,
        output_dir=Path(output_dir),
        config=config,
        transition_budget=transition_budget,
        rollout_backend=rollout_backend,
        num_envs=num_envs,
        algorithm_name=algorithm_name,
    )
