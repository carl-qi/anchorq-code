from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from robotwin_benchmark.config import ConfigurationError, ProtocolConfig, load_protocol
from robotwin_benchmark.metadata import load_runtime_lock, validate_static_configuration
from robotwin_benchmark.task_registry import load_task_registry

ROOT = Path(__file__).resolve().parents[1]


def test_checked_in_protocols_and_registry_are_consistent() -> None:
    registry = load_task_registry(ROOT / "configs" / "task_registry.yaml")
    runtime_lock = load_runtime_lock(ROOT / "runtime" / "runtime.lock.yaml")

    # place_object_scale stays in the registry but is excluded from selection.
    assert len(registry.tasks) == 50
    assert len(registry.names()) == 49
    assert registry["place_object_scale"].status == "excluded"
    assert not registry["place_object_scale"].screenable
    assert registry["handover_mic"].step_limit == 600
    assert registry["put_bottles_dustbin"].step_limit == 1700
    assert registry["handover_mic"].bimanual_class == "required"

    for name in ("protocol_official_easy.yaml", "protocol_model_card.yaml"):
        protocol = load_protocol(ROOT / "configs" / name)
        validate_static_configuration(protocol, registry, runtime_lock)

    official = load_protocol(ROOT / "configs" / "protocol_official_easy.yaml")
    model_card = load_protocol(ROOT / "configs" / "protocol_model_card.yaml")
    assert official.simulator.resolve_step_limit(600) == 600
    assert model_card.simulator.fixed_step_limit == 1200
    assert model_card.simulator.resolve_step_limit(600) == 1200
    assert not model_card.simulator.robotwin_eval_mode
    assert official.simulator.robotwin_eval_mode
    assert model_card.seeds.start == 1000
    assert model_card.seeds.policy_seed_offset == 0
    assert model_card.policy.noise_mode == "policy_rng"
    assert not model_card.policy.compile_model
    assert model_card.policy.cudnn_benchmark
    assert model_card.policy.allow_tf32


def test_protocol_rejects_string_boolean() -> None:
    path = ROOT / "configs" / "protocol_official_easy.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["simulator"]["expert_prefilter"] = "true"

    with pytest.raises(ConfigurationError, match="must be a boolean"):
        ProtocolConfig.from_mapping(raw, path)


def test_protocol_rejects_inconsistent_seed_prefilter() -> None:
    path = ROOT / "configs" / "protocol_official_easy.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["seeds"]["mode"] = "sequential"

    with pytest.raises(ConfigurationError, match="expert_prefilter"):
        ProtocolConfig.from_mapping(raw, path)


def test_protocol_rejects_missing_policy_seed_offset() -> None:
    path = ROOT / "configs" / "protocol_official_easy.yaml"
    raw = deepcopy(yaml.safe_load(path.read_text(encoding="utf-8")))
    del raw["seeds"]["policy_seed_offset"]

    with pytest.raises(ConfigurationError, match="policy_seed_offset"):
        ProtocolConfig.from_mapping(raw, path)


def test_fixed_step_limit_is_required_for_non_task_horizon() -> None:
    path = ROOT / "configs" / "protocol_model_card.yaml"
    raw = deepcopy(yaml.safe_load(path.read_text(encoding="utf-8")))
    del raw["simulator"]["fixed_step_limit"]

    with pytest.raises(ConfigurationError, match="fixed_step_limit"):
        ProtocolConfig.from_mapping(raw, path)


def test_registry_rejects_duplicate_task_request() -> None:
    registry = load_task_registry(ROOT / "configs" / "task_registry.yaml")

    with pytest.raises(ConfigurationError, match="more than once"):
        registry.resolve(["handover_mic", "handover_mic"])
