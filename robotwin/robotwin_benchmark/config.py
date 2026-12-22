"""Strict configuration loading for reproducible RoboTwin evaluations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigurationError(ValueError):
    """Raised when a benchmark configuration is internally inconsistent."""


def _required(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ConfigurationError(f"Missing required key {context}.{key}")
    return mapping[key]


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigurationError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigurationError(f"{name} must be a positive integer, got {value!r}")
    return value


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigurationError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _probability(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ConfigurationError(f"{name} must be numeric, got {value!r}")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} must be numeric, got {value!r}") from exc
    if not 0.0 <= result <= 1.0:
        raise ConfigurationError(f"{name} must be in [0, 1], got {value!r}")
    return result


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigurationError(f"{name} must be a boolean, got {value!r}")
    return value


def _revision(value: Any, name: str) -> str:
    revision = _string(value, name)
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ConfigurationError(f"{name} must be a full 40-character lowercase commit")
    return revision


@dataclass(frozen=True)
class RevisionConfig:
    robotwin: str
    lerobot: str
    checkpoint: str


@dataclass(frozen=True)
class SimulatorConfig:
    task_config: str
    expert_prefilter: bool
    robotwin_eval_mode: bool
    use_task_step_limits: bool
    fixed_step_limit: int | None
    clear_cache_frequency: int

    def resolve_step_limit(self, task_step_limit: int) -> int:
        if self.use_task_step_limits:
            return task_step_limit
        if self.fixed_step_limit is None:
            raise ConfigurationError("A fixed simulator step limit is required")
        return self.fixed_step_limit


@dataclass(frozen=True)
class SeedConfig:
    mode: str
    start: int
    instruction_seed_offset: int
    policy_seed_offset: int


@dataclass(frozen=True)
class InstructionConfig:
    mode: str
    instruction_type: str
    max_descriptions: int


@dataclass(frozen=True)
class PolicyConfig:
    model_id: str
    action_chunk_size: int
    execution_horizon: int
    inference_steps: int
    noise_mode: str
    device: str
    compile_model: bool
    cudnn_benchmark: bool
    allow_tf32: bool


@dataclass(frozen=True)
class ScreeningConfig:
    pilot_episodes: int
    confirmation_episodes: int
    pilot_recheck_low: float
    pilot_recheck_high: float


@dataclass(frozen=True)
class SelectionConfig:
    task_count: int
    success_low: float
    success_high: float
    preferred_low: float
    preferred_high: float


@dataclass(frozen=True)
class ProtocolConfig:
    schema_version: int
    name: str
    revisions: RevisionConfig
    simulator: SimulatorConfig
    seeds: SeedConfig
    instructions: InstructionConfig
    policy: PolicyConfig
    screening: ScreeningConfig
    selection: SelectionConfig
    source_path: Path

    @classmethod
    def from_mapping(cls, raw: dict[str, Any], source_path: Path) -> ProtocolConfig:
        schema_version = _required(raw, "schema_version", "protocol")
        if isinstance(schema_version, bool) or schema_version != 1:
            raise ConfigurationError(f"Unsupported protocol schema_version {schema_version!r}")

        revisions_raw = _mapping(_required(raw, "revisions", "protocol"), "revisions")
        simulator_raw = _mapping(_required(raw, "simulator", "protocol"), "simulator")
        seeds_raw = _mapping(_required(raw, "seeds", "protocol"), "seeds")
        instructions_raw = _mapping(_required(raw, "instructions", "protocol"), "instructions")
        policy_raw = _mapping(_required(raw, "policy", "protocol"), "policy")
        screening_raw = _mapping(_required(raw, "screening", "protocol"), "screening")
        selection_raw = _mapping(_required(raw, "selection", "protocol"), "selection")

        task_config = _string(_required(simulator_raw, "task_config", "simulator"), "simulator.task_config")
        if task_config not in {"demo_clean", "demo_randomized"}:
            raise ConfigurationError(
                f"simulator.task_config must be demo_clean or demo_randomized, got {task_config!r}"
            )

        seed_mode = _string(_required(seeds_raw, "mode", "seeds"), "seeds.mode")
        if seed_mode not in {"expert_success", "sequential"}:
            raise ConfigurationError(f"seeds.mode must be expert_success or sequential, got {seed_mode!r}")
        expert_prefilter = _boolean(
            _required(simulator_raw, "expert_prefilter", "simulator"),
            "simulator.expert_prefilter",
        )
        if expert_prefilter != (seed_mode == "expert_success"):
            raise ConfigurationError(
                "simulator.expert_prefilter must be true exactly when seeds.mode is expert_success"
            )
        use_task_step_limits = _boolean(
            _required(simulator_raw, "use_task_step_limits", "simulator"),
            "simulator.use_task_step_limits",
        )
        robotwin_eval_mode = _boolean(
            _required(simulator_raw, "robotwin_eval_mode", "simulator"),
            "simulator.robotwin_eval_mode",
        )
        if robotwin_eval_mode != use_task_step_limits:
            raise ConfigurationError(
                "simulator.robotwin_eval_mode must be true exactly when "
                "use_task_step_limits is true"
            )
        fixed_step_limit_raw = simulator_raw.get("fixed_step_limit")
        if use_task_step_limits:
            if fixed_step_limit_raw is not None:
                raise ConfigurationError(
                    "simulator.fixed_step_limit must be omitted when use_task_step_limits=true"
                )
            fixed_step_limit = None
        else:
            fixed_step_limit = _positive_int(
                _required(simulator_raw, "fixed_step_limit", "simulator"),
                "simulator.fixed_step_limit",
            )

        instruction_mode = _string(_required(instructions_raw, "mode", "instructions"), "instructions.mode")
        if instruction_mode not in {"official", "task_name"}:
            raise ConfigurationError(f"instructions.mode must be official or task_name, got {instruction_mode!r}")
        instruction_type = _string(_required(instructions_raw, "type", "instructions"), "instructions.type")
        if instruction_type not in {"seen", "unseen"}:
            raise ConfigurationError(f"instructions.type must be seen or unseen, got {instruction_type!r}")

        action_chunk_size = _positive_int(
            _required(policy_raw, "action_chunk_size", "policy"), "policy.action_chunk_size"
        )
        execution_horizon = _positive_int(
            _required(policy_raw, "execution_horizon", "policy"), "policy.execution_horizon"
        )
        if execution_horizon > action_chunk_size:
            raise ConfigurationError(
                "policy.execution_horizon cannot exceed policy.action_chunk_size "
                f"({execution_horizon} > {action_chunk_size})"
            )
        noise_mode = _string(_required(policy_raw, "noise_mode", "policy"), "policy.noise_mode")
        if noise_mode not in {"explicit_numpy", "policy_rng"}:
            raise ConfigurationError(
                "policy.noise_mode must be explicit_numpy or policy_rng, "
                f"got {noise_mode!r}"
            )

        success_low = _probability(_required(selection_raw, "success_low", "selection"), "selection.success_low")
        success_high = _probability(_required(selection_raw, "success_high", "selection"), "selection.success_high")
        preferred_low = _probability(_required(selection_raw, "preferred_low", "selection"), "selection.preferred_low")
        preferred_high = _probability(
            _required(selection_raw, "preferred_high", "selection"), "selection.preferred_high"
        )
        if not success_low < preferred_low < preferred_high < success_high:
            raise ConfigurationError(
                "Selection thresholds must satisfy success_low < preferred_low < preferred_high < success_high"
            )

        pilot_recheck_low = _probability(
            _required(screening_raw, "pilot_recheck_low", "screening"),
            "screening.pilot_recheck_low",
        )
        pilot_recheck_high = _probability(
            _required(screening_raw, "pilot_recheck_high", "screening"),
            "screening.pilot_recheck_high",
        )
        if pilot_recheck_low >= pilot_recheck_high:
            raise ConfigurationError("screening.pilot_recheck_low must be below pilot_recheck_high")

        return cls(
            schema_version=1,
            name=_string(_required(raw, "name", "protocol"), "protocol.name"),
            revisions=RevisionConfig(
                robotwin=_revision(_required(revisions_raw, "robotwin", "revisions"), "revisions.robotwin"),
                lerobot=_revision(_required(revisions_raw, "lerobot", "revisions"), "revisions.lerobot"),
                checkpoint=_revision(_required(revisions_raw, "checkpoint", "revisions"), "revisions.checkpoint"),
            ),
            simulator=SimulatorConfig(
                task_config=task_config,
                expert_prefilter=expert_prefilter,
                robotwin_eval_mode=robotwin_eval_mode,
                use_task_step_limits=use_task_step_limits,
                fixed_step_limit=fixed_step_limit,
                clear_cache_frequency=_positive_int(
                    _required(simulator_raw, "clear_cache_frequency", "simulator"),
                    "simulator.clear_cache_frequency",
                ),
            ),
            seeds=SeedConfig(
                mode=seed_mode,
                start=_integer(_required(seeds_raw, "start", "seeds"), "seeds.start"),
                instruction_seed_offset=_integer(
                    _required(seeds_raw, "instruction_seed_offset", "seeds"),
                    "seeds.instruction_seed_offset",
                ),
                policy_seed_offset=_integer(
                    _required(seeds_raw, "policy_seed_offset", "seeds"),
                    "seeds.policy_seed_offset",
                ),
            ),
            instructions=InstructionConfig(
                mode=instruction_mode,
                instruction_type=instruction_type,
                max_descriptions=_positive_int(
                    _required(instructions_raw, "max_descriptions", "instructions"),
                    "instructions.max_descriptions",
                ),
            ),
            policy=PolicyConfig(
                model_id=_string(_required(policy_raw, "model_id", "policy"), "policy.model_id"),
                action_chunk_size=action_chunk_size,
                execution_horizon=execution_horizon,
                inference_steps=_positive_int(
                    _required(policy_raw, "inference_steps", "policy"),
                    "policy.inference_steps",
                ),
                noise_mode=noise_mode,
                device=_string(_required(policy_raw, "device", "policy"), "policy.device"),
                compile_model=_boolean(_required(policy_raw, "compile_model", "policy"), "policy.compile_model"),
                cudnn_benchmark=_boolean(
                    _required(policy_raw, "cudnn_benchmark", "policy"),
                    "policy.cudnn_benchmark",
                ),
                allow_tf32=_boolean(
                    _required(policy_raw, "allow_tf32", "policy"), "policy.allow_tf32"
                ),
            ),
            screening=ScreeningConfig(
                pilot_episodes=_positive_int(
                    _required(screening_raw, "pilot_episodes", "screening"),
                    "screening.pilot_episodes",
                ),
                confirmation_episodes=_positive_int(
                    _required(screening_raw, "confirmation_episodes", "screening"),
                    "screening.confirmation_episodes",
                ),
                pilot_recheck_low=pilot_recheck_low,
                pilot_recheck_high=pilot_recheck_high,
            ),
            selection=SelectionConfig(
                task_count=_positive_int(_required(selection_raw, "task_count", "selection"), "selection.task_count"),
                success_low=success_low,
                success_high=success_high,
                preferred_low=preferred_low,
                preferred_high=preferred_high,
            ),
            source_path=source_path.resolve(),
        )


def load_protocol(path: str | Path) -> ProtocolConfig:
    source_path = Path(path)
    with source_path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    return ProtocolConfig.from_mapping(_mapping(raw, "protocol"), source_path)
