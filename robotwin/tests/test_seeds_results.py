from __future__ import annotations

from pathlib import Path

import pytest

from robotwin_benchmark.config import load_protocol
from robotwin_benchmark.results import (
    pilot_recheck_tasks,
    select_tasks,
    summarize_records,
    wilson_interval,
    write_selection_manifest,
)
from robotwin_benchmark.seeds import (
    generate_seed_manifest,
    load_seed_manifest,
    save_seed_manifest,
)
from robotwin_benchmark.task_registry import load_task_registry
from robotwin_benchmark.types import SeedValidation

ROOT = Path(__file__).resolve().parents[1]


def test_seed_generation_is_resumable_and_preserves_episode_indices(tmp_path: Path) -> None:
    updates = []

    def validate(seed: int, episode_index: int) -> SeedValidation:
        return SeedValidation(
            task="task",
            seed=seed,
            episode_index=episode_index,
            expert_success=seed % 2 == 0,
            episode_info={},
        )

    manifest = generate_seed_manifest(
        task="task",
        protocol="protocol",
        start_seed=10,
        count=3,
        validate=validate,
        on_update=updates.append,
    )
    assert [record.seed for record in manifest.successful] == [10, 12, 14]
    assert [record.episode_index for record in manifest.records] == [0, 1, 1, 2, 2]
    assert len(updates) == 5

    path = tmp_path / "seeds.json"
    save_seed_manifest(manifest, path)
    loaded = load_seed_manifest(path)
    resumed = generate_seed_manifest(
        task="task",
        protocol="protocol",
        start_seed=10,
        count=4,
        validate=validate,
        initial_records=loaded.records,
    )
    assert [record.seed for record in resumed.successful] == [10, 12, 14, 16]


def test_summary_collapses_failed_retry() -> None:
    base = {
        "schema_version": 1,
        "protocol": "p",
        "task": "handover_mic",
        "split": "confirmation",
        "seed": 1,
        "policy_decisions": 2,
        "simulator_steps": 10,
    }
    summaries = summarize_records(
        [
            {**base, "status": "error", "success": False},
            {**base, "status": "completed", "success": True},
        ]
    )

    assert summaries[0]["attempts"] == 2
    assert summaries[0]["episodes"] == 1
    assert summaries[0]["errors"] == 0
    assert summaries[0]["success_rate"] == 1.0


def test_wilson_interval_handles_empty_and_nonempty_samples() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)
    low, high = wilson_interval(5, 10)
    assert low < 0.5 < high


def test_selection_uses_strict_band_and_confirmation_gate(tmp_path: Path) -> None:
    protocol = load_protocol(ROOT / "configs" / "protocol_official_easy.yaml")
    registry = load_task_registry(ROOT / "configs" / "task_registry.yaml")
    qualifying = [
        "handover_mic",
        "scan_object",
        "move_stapler_pad",
        "handover_block",
        "place_can_basket",
        "place_cans_plasticbox",
        "place_object_basket",
        "put_bottles_dustbin",
        "pick_dual_bottles",
        "place_dual_shoes",
    ]
    summaries = [
        {
            "protocol": protocol.name,
            "task": task,
            "split": "confirmation",
            "episodes": 100,
            "successes": 20,
            "success_rate": 0.20,
            "errors": 0,
        }
        for task in qualifying
    ]
    summaries.extend(
        [
            {
                "protocol": protocol.name,
                "task": "adjust_bottle",
                "split": "confirmation",
                "episodes": 100,
                "successes": 10,
                "success_rate": 0.10,
                "errors": 0,
            },
            {
                "protocol": protocol.name,
                "task": "beat_block_hammer",
                "split": "confirmation",
                "episodes": 100,
                "successes": 40,
                "success_rate": 0.40,
                "errors": 0,
            },
            {
                "protocol": protocol.name,
                "task": "lift_pot",
                "split": "confirmation",
                "episodes": 99,
                "successes": 20,
                "success_rate": 20 / 99,
                "errors": 0,
            },
        ]
    )

    selected = select_tasks(
        summaries=summaries,
        registry=registry,
        selection=protocol.selection,
        protocol=protocol.name,
        required_episodes=100,
    )
    assert len(selected) == 10
    assert {item["task"] for item in selected} == set(qualifying)

    output = tmp_path / "selected.yaml"
    write_selection_manifest(
        selected=selected,
        protocol_name=protocol.name,
        selection=protocol.selection,
        required_episodes=100,
        path=output,
    )
    assert output.exists()

    with pytest.raises(ValueError, match="Refusing to freeze"):
        write_selection_manifest(
            selected=selected[:-1],
            protocol_name=protocol.name,
            selection=protocol.selection,
            required_episodes=100,
            path=output,
        )


def test_pilot_recheck_requires_complete_error_free_pilot() -> None:
    summaries = [
        {
            "protocol": "p",
            "task": "good",
            "split": "pilot",
            "episodes": 20,
            "success_rate": 0.25,
            "errors": 0,
        },
        {
            "protocol": "p",
            "task": "error",
            "split": "pilot",
            "episodes": 20,
            "success_rate": 0.25,
            "errors": 1,
        },
    ]
    assert pilot_recheck_tasks(
        summaries=summaries,
        protocol="p",
        required_episodes=20,
        low=0.05,
        high=0.5,
    ) == ["good"]
