"""Expert-success seed manifest generation and validation."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .types import SeedValidation


@dataclass(frozen=True)
class TaskSeedManifest:
    task: str
    protocol: str
    start_seed: int
    requested_count: int
    records: tuple[SeedValidation, ...]

    @property
    def successful(self) -> tuple[SeedValidation, ...]:
        return tuple(record for record in self.records if record.expert_success)

    def to_json(self) -> dict:
        return {
            "schema_version": 1,
            "task": self.task,
            "protocol": self.protocol,
            "start_seed": self.start_seed,
            "requested_count": self.requested_count,
            "records": [record.to_json() for record in self.records],
        }


def _validate_records(
    records: Iterable[SeedValidation],
    *,
    task: str,
    start_seed: int,
) -> tuple[SeedValidation, ...]:
    checked = tuple(records)
    success_count = 0
    for offset, record in enumerate(checked):
        if record.task != task:
            raise ValueError(f"Seed record task mismatch: expected {task!r}, got {record.task!r}")
        expected_seed = start_seed + offset
        if record.seed != expected_seed:
            raise ValueError(f"Seed records must be contiguous: expected {expected_seed}, got {record.seed}")
        if record.episode_index != success_count:
            raise ValueError(f"Seed {record.seed} has episode_index={record.episode_index}; expected {success_count}")
        success_count += int(record.expert_success)
    return checked


def generate_seed_manifest(
    *,
    task: str,
    protocol: str,
    start_seed: int,
    count: int,
    validate: Callable[[int, int], SeedValidation],
    max_candidates: int | None = None,
    initial_records: Iterable[SeedValidation] = (),
    on_update: Callable[[TaskSeedManifest], None] | None = None,
) -> TaskSeedManifest:
    """Scan candidate seeds until ``count`` expert-success seeds are found.

    ``initial_records`` and ``on_update`` make long expert rollouts resumable.
    The callback receives a valid manifest after every attempted candidate.
    """
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    if start_seed < 0:
        raise ValueError(f"start_seed must be non-negative, got {start_seed}")
    candidate_limit = max_candidates if max_candidates is not None else count * 20
    if candidate_limit < count:
        raise ValueError("max_candidates cannot be below count")

    records = list(_validate_records(initial_records, task=task, start_seed=start_seed))
    if len(records) > candidate_limit:
        raise ValueError("Initial seed records exceed max_candidates")

    while sum(record.expert_success for record in records) < count:
        if len(records) >= candidate_limit:
            raise RuntimeError(
                f"Found only {sum(record.expert_success for record in records)} valid seeds "
                f"for {task} after {candidate_limit} candidates"
            )
        seed = start_seed + len(records)
        episode_index = sum(record.expert_success for record in records)
        record = validate(seed, episode_index)
        if record.seed != seed or record.episode_index != episode_index or record.task != task:
            raise ValueError("Seed validator returned a record for the wrong candidate")
        records.append(record)
        manifest = TaskSeedManifest(
            task=task,
            protocol=protocol,
            start_seed=start_seed,
            requested_count=count,
            records=tuple(records),
        )
        if on_update is not None:
            on_update(manifest)

    return TaskSeedManifest(
        task=task,
        protocol=protocol,
        start_seed=start_seed,
        requested_count=count,
        records=tuple(records),
    )


def save_seed_manifest(manifest: TaskSeedManifest, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(manifest.to_json(), stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, destination)


def load_seed_manifest(path: str | Path, *, require_complete: bool = True) -> TaskSeedManifest:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError(f"Unsupported seed manifest schema in {path}")
    records = tuple(
        SeedValidation(
            task=str(record["task"]),
            seed=int(record["seed"]),
            episode_index=int(record["episode_index"]),
            expert_success=bool(record["expert_success"]),
            episode_info=record.get("episode_info"),
            error=record.get("error"),
        )
        for record in raw["records"]
    )
    manifest = TaskSeedManifest(
        task=str(raw["task"]),
        protocol=str(raw["protocol"]),
        start_seed=int(raw["start_seed"]),
        requested_count=int(raw["requested_count"]),
        records=_validate_records(
            records,
            task=str(raw["task"]),
            start_seed=int(raw["start_seed"]),
        ),
    )
    if require_complete and len(manifest.successful) < manifest.requested_count:
        raise ValueError(f"Seed manifest {path} is incomplete")
    return manifest
