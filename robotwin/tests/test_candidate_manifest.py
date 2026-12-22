from __future__ import annotations

from pathlib import Path

import yaml

from robotwin_benchmark.task_registry import load_task_registry

ROOT = Path(__file__).resolve().parents[1]


def test_candidate_manifest_covers_every_unpublished_task_once() -> None:
    registry = load_task_registry(ROOT / "configs" / "task_registry.yaml")
    raw = yaml.safe_load((ROOT / "configs" / "candidates.yaml").read_text(encoding="utf-8"))
    tier_names = [
        task
        for key, tasks in raw.items()
        if key.startswith("tier_")
        for task in tasks
    ]

    assert len(tier_names) == len(set(tier_names))
    unpublished = {
        name
        for name, task in registry.tasks.items()
        if task.published_easy_success is None
    }
    assert unpublished <= set(tier_names)

    published_in_band = {
        name
        for name, task in registry.tasks.items()
        if task.published_easy_success is not None
        and 0.10 < task.published_easy_success < 0.40
    }
    assert set(raw["tier_1_published_in_band"]) == published_in_band
