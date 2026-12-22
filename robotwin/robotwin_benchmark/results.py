"""Episode persistence, statistical summaries, and guarded task selection."""

from __future__ import annotations

import csv
import fcntl
import json
import math
import os
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from .config import SelectionConfig
from .task_registry import TaskRegistry
from .types import EpisodeResult

EpisodeKey = tuple[str, str, str, int]


def _record_key(record: dict[str, Any]) -> EpisodeKey:
    return (
        str(record.get("protocol", "unknown")),
        str(record["task"]),
        str(record["split"]),
        int(record["seed"]),
    )


def append_episode(path: str | Path, result: EpisodeResult) -> None:
    """Append one durable JSONL record, serialized across local worker processes."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        stream.write(json.dumps(result.to_json(), sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def load_episode_records(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    records = []
    for path_value in paths:
        path = Path(path_value)
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}") from exc
                if record.get("schema_version", 1) != 1:
                    raise ValueError(f"Unsupported episode schema in {path}:{line_number}")
                _record_key(record)
                records.append(record)
    return records


def latest_episode_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse retries by protocol/task/split/seed, retaining the last attempt."""
    latest: dict[EpisodeKey, dict[str, Any]] = {}
    for record in records:
        latest[_record_key(record)] = record
    return list(latest.values())


def completed_episode_keys(records: Iterable[dict[str, Any]]) -> set[EpisodeKey]:
    return {_record_key(record) for record in latest_episode_records(records) if record.get("status") == "completed"}


def wilson_interval(
    successes: int,
    trials: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    if trials <= 0:
        return 0.0, 1.0
    probability = successes / trials
    denominator = 1 + z * z / trials
    center = (probability + z * z / (2 * trials)) / denominator
    margin = z * math.sqrt(probability * (1 - probability) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def summarize_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    all_records = list(records)
    attempts = Counter(
        (str(record.get("protocol", "unknown")), str(record["task"]), str(record["split"])) for record in all_records
    )
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in latest_episode_records(all_records):
        grouped[
            (
                str(record.get("protocol", "unknown")),
                str(record["task"]),
                str(record["split"]),
            )
        ].append(record)

    summaries = []
    for (protocol, task, split), task_records in sorted(grouped.items()):
        completed = [record for record in task_records if record.get("status") == "completed"]
        successes = sum(bool(record.get("success")) for record in completed)
        low, high = wilson_interval(successes, len(completed))
        summaries.append(
            {
                "protocol": protocol,
                "task": task,
                "split": split,
                "attempts": attempts[(protocol, task, split)],
                "episodes": len(completed),
                "successes": successes,
                "success_rate": successes / len(completed) if completed else None,
                "wilson_95_low": low,
                "wilson_95_high": high,
                "errors": len(task_records) - len(completed),
                "mean_policy_decisions": (
                    sum(int(record["policy_decisions"]) for record in completed) / len(completed) if completed else None
                ),
                "mean_simulator_steps": (
                    sum(int(record["simulator_steps"]) for record in completed) / len(completed) if completed else None
                ),
            }
        )
    return summaries


def write_summaries(summaries: list[dict[str, Any]], output_dir: str | Path) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "summary.json"
    csv_path = destination / "summary.csv"

    temporary = json_path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(summaries, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, json_path)

    fieldnames = (
        list(summaries[0])
        if summaries
        else [
            "protocol",
            "task",
            "split",
            "attempts",
            "episodes",
            "successes",
            "success_rate",
            "errors",
        ]
    )
    temporary_csv = csv_path.with_suffix(".csv.tmp")
    with temporary_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary_csv, csv_path)


def pilot_recheck_tasks(
    *,
    summaries: Iterable[dict[str, Any]],
    protocol: str,
    required_episodes: int,
    low: float,
    high: float,
) -> list[str]:
    return sorted(
        str(summary["task"])
        for summary in summaries
        if summary.get("protocol") == protocol
        and summary.get("split") == "pilot"
        and int(summary.get("episodes", 0)) >= required_episodes
        and int(summary.get("errors", 0)) == 0
        and summary.get("success_rate") is not None
        and low <= float(summary["success_rate"]) <= high
    )


def select_tasks(
    *,
    summaries: Iterable[dict[str, Any]],
    registry: TaskRegistry,
    selection: SelectionConfig,
    protocol: str,
    split: str = "confirmation",
    required_episodes: int | None = None,
) -> list[dict[str, Any]]:
    candidates = []
    midpoint = (selection.preferred_low + selection.preferred_high) / 2
    for summary in summaries:
        rate = summary.get("success_rate")
        if (
            summary.get("protocol") != protocol
            or summary.get("split") != split
            or rate is None
            or int(summary.get("errors", 0)) != 0
            or (required_episodes is not None and int(summary.get("episodes", 0)) < required_episodes)
            or not selection.success_low < float(rate) < selection.success_high
        ):
            continue
        task = registry[str(summary["task"])]
        if not task.screenable:
            continue
        in_preferred_band = selection.preferred_low <= float(rate) <= selection.preferred_high
        candidates.append(
            {
                **summary,
                "bimanual_class": task.bimanual_class,
                "bimanual_priority": task.bimanual_priority,
                "_rank": (
                    -task.bimanual_priority,
                    -int(in_preferred_band),
                    abs(float(rate) - midpoint),
                    task.name,
                ),
            }
        )
    candidates.sort(key=lambda item: item["_rank"])
    selected = candidates[: selection.task_count]
    for item in selected:
        item.pop("_rank", None)
    return selected


def write_selection_manifest(
    *,
    selected: list[dict[str, Any]],
    protocol_name: str,
    selection: SelectionConfig,
    required_episodes: int,
    path: str | Path,
) -> None:
    if len(selected) != selection.task_count:
        raise ValueError(
            f"Refusing to freeze selection: found {len(selected)} qualifying tasks, need {selection.task_count}"
        )
    payload = {
        "schema_version": 1,
        "status": "frozen",
        "protocol": protocol_name,
        "generated_at": datetime.now(UTC).isoformat(),
        "criteria": {
            "required_confirmation_episodes": required_episodes,
            "success_rate_strictly_above": selection.success_low,
            "success_rate_strictly_below": selection.success_high,
            "preferred_band_inclusive": [
                selection.preferred_low,
                selection.preferred_high,
            ],
            "ranking": "bimanual_priority, preferred_band, distance_to_band_midpoint, task",
        },
        "selected_tasks": selected,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(payload, stream, sort_keys=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, destination)
