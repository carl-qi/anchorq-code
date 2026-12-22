"""Versioned RoboTwin task metadata used by screening and selection."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .config import ConfigurationError

ALLOWED_STATUSES = {"excluded", "needs_validation", "supported"}
ALLOWED_BIMANUAL_CLASSES = {"required", "likely", "not_required", "unreviewed"}
BIMANUAL_PRIORITIES = {
    "required": 3,
    "likely": 2,
    "not_required": 1,
    "unreviewed": 0,
}


@dataclass(frozen=True)
class TaskSpec:
    name: str
    step_limit: int
    status: str
    bimanual_class: str
    bimanual_priority: int
    published_easy_success: float | None
    note: str | None = None

    @property
    def screenable(self) -> bool:
        return self.status != "excluded"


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

    def names(self, include_excluded: bool = False) -> list[str]:
        return [name for name, task in self.tasks.items() if include_excluded or task.screenable]

    def resolve(
        self,
        requested: Iterable[str] | None,
        *,
        include_excluded: bool = False,
    ) -> list[TaskSpec]:
        if requested is None:
            return [self.tasks[name] for name in self.names(include_excluded=include_excluded)]
        resolved = []
        seen = set()
        for name in requested:
            if name in seen:
                raise ConfigurationError(f"Task {name!r} was requested more than once")
            seen.add(name)
            task = self[name]
            if not include_excluded and not task.screenable:
                raise ConfigurationError(f"Task {name!r} is excluded: {task.note or 'no reason recorded'}")
            resolved.append(task)
        return resolved


def _parse_task(name: str, raw: dict[str, Any]) -> TaskSpec:
    status = str(raw.get("status", "supported"))
    if status not in ALLOWED_STATUSES:
        raise ConfigurationError(f"Task {name}: unsupported status {status!r}")

    bimanual_class = str(raw.get("bimanual_class", "unreviewed"))
    if bimanual_class not in ALLOWED_BIMANUAL_CLASSES:
        raise ConfigurationError(f"Task {name}: invalid bimanual_class {bimanual_class!r}")

    step_limit = raw.get("step_limit")
    if isinstance(step_limit, bool) or not isinstance(step_limit, int) or step_limit <= 0:
        raise ConfigurationError(f"Task {name}: step_limit must be a positive integer")

    priority = raw.get("bimanual_priority", 0)
    if isinstance(priority, bool) or not isinstance(priority, int) or not 0 <= priority <= 3:
        raise ConfigurationError(f"Task {name}: bimanual_priority must be an integer in [0, 3]")

    expected_priority = BIMANUAL_PRIORITIES[bimanual_class]
    if priority != expected_priority:
        raise ConfigurationError(
            f"Task {name}: bimanual_class {bimanual_class!r} requires priority {expected_priority}, got {priority}"
        )

    published = raw.get("published_easy_success")
    if published is not None:
        if isinstance(published, bool):
            raise ConfigurationError(f"Task {name}: published_easy_success must be numeric")
        published = float(published)
        if not 0.0 <= published <= 1.0:
            raise ConfigurationError(f"Task {name}: published_easy_success must be in [0, 1]")

    note = raw.get("note")
    return TaskSpec(
        name=name,
        step_limit=step_limit,
        status=status,
        bimanual_class=bimanual_class,
        bimanual_priority=priority,
        published_easy_success=published,
        note=str(note) if note is not None else None,
    )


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
        tasks[name] = _parse_task(name, task_raw)
    if len(tasks) != 50:
        raise ConfigurationError(f"Expected 50 RoboTwin tasks, found {len(tasks)}")
    return TaskRegistry(tasks, source_path, revision)
