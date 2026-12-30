"""Task metadata for the six RoboTwin benchmark tasks."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

from .config import ConfigurationError

@dataclass(frozen=True)
class TaskSpec:
    name: str
    step_limit: int


class TaskRegistry:
    def __init__(self, tasks: dict[str, TaskSpec], source_path: Path, robotwin_revision: str):
        self.tasks = tasks
        self.source_path = source_path.resolve()
        self.robotwin_revision = robotwin_revision

    def __getitem__(self, name: str) -> TaskSpec:
        try:
            return self.tasks[name]
        except KeyError as exc:
            raise ConfigurationError(f"Unknown RoboTwin task {name!r}") from exc

    def resolve(self, requested: Iterable[str] | None) -> list[TaskSpec]:
        names = list(self.tasks if requested is None else requested)
        if len(set(names)) != len(names):
            raise ConfigurationError("A task was requested more than once")
        return [self[name] for name in names]


def load_task_registry(path: str | Path) -> TaskRegistry:
    source_path = Path(path)
    with source_path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ConfigurationError("Task registry must be a mapping")
    schema_version = raw.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != 1:
        raise ConfigurationError(f"Unsupported task registry schema_version {schema_version!r}")
    revision = raw.get("robotwin_revision")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ConfigurationError("task registry robotwin_revision must be a full commit")
    tasks_raw = raw.get("tasks")
    if not isinstance(tasks_raw, dict):
        raise ConfigurationError("Task registry must contain a tasks mapping")
    tasks = {}
    for name, task_raw in tasks_raw.items():
        if not isinstance(name, str) or not isinstance(task_raw, dict):
            raise ConfigurationError("Task registry entries must map task names to mappings")
        limit = task_raw.get("step_limit")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ConfigurationError(f"Task {name}: step_limit must be a positive integer")
        tasks[name] = TaskSpec(name, limit)
    if not tasks:
        raise ConfigurationError("The task registry is empty")
    return TaskRegistry(tasks, source_path, revision)
