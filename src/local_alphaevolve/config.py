# Copyright 2026 local-alphaevolve contributors
# Adapted in part from Google DeepMind's AlphaEvolve
# (Copyright 2026 Google LLC).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configuration dataclasses and YAML loader for local-alphaevolve."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import pathlib
from typing import Any

import yaml

from local_alphaevolve import exceptions

_VALID_EVALUATOR_MODES = frozenset({"auto", "function", "cli"})
_VALID_ENSEMBLE_STRATEGIES = frozenset(
    {"weighted", "ucb1", "discounted_ucb", "tiered"}
)
_VALID_LLM_TIERS = frozenset({"fast", "medium", "frontier"})
_VALID_EFFORTS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"}
)
_VALID_SELECTION_STRATEGIES = frozenset({"softmax", "puct", "hybrid"})
_VALID_PROMPT_STYLES = frozenset({"alphaevolve", "era_plan_rewrite", "hybrid"})


def _parse_str_list(raw: Any, field_name: str) -> list[str]:
    """Validates and converts a sequence into a list of strings.

    Args:
      raw: Raw value from configuration data.
      field_name: Configuration field name for error reporting.

    Returns:
      List of string values.

    Raises:
      ConfigError: If ``raw`` is not a list or tuple.
    """
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise exceptions.ConfigError(
            f"{field_name} must be a list of strings, got {type(raw).__name__}."
        )
    return [str(item) for item in raw]


def _parse_str_mapping(raw: Any, field_name: str) -> dict[str, str]:
    """Validates and converts a mapping into a string-to-string dictionary.

    Args:
      raw: Raw value from configuration data.
      field_name: Configuration field name for error reporting.

    Returns:
      Dictionary with string keys and string values.

    Raises:
      ConfigError: If ``raw`` is not a mapping.
    """
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise exceptions.ConfigError(
            f"{field_name} must be a mapping, got {type(raw).__name__}."
        )
    return {str(key): str(val) for key, val in raw.items()}


def _parse_feature_bins(
    raw: Any,
) -> dict[str, tuple[float, float, int]]:
    """Validates and parses MAP-Elites feature bin specifications.

    Args:
      raw: Mapping of feature names to ``(low, high, num_bins)`` triples.

    Returns:
      Validated dictionary of feature bin tuples.

    Raises:
      ConfigError: If the specification is malformed or has invalid bounds.
    """
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise exceptions.ConfigError(
            f"feature_bins must be a mapping, got {type(raw).__name__}."
        )
    parsed: dict[str, tuple[float, float, int]] = {}
    for name, spec in raw.items():
        if not isinstance(spec, (list, tuple)) or len(spec) != 3:
            raise exceptions.ConfigError(
                f"feature_bins[{name!r}] must be [low, high, num_bins]."
            )
        low = float(spec[0])
        high = float(spec[1])
        num_bins = int(spec[2])
        if num_bins <= 0 or high <= low:
            raise exceptions.ConfigError(
                f"Invalid feature_bins[{name!r}]: low={low}, high={high}, "
                f"num_bins={num_bins}."
            )
        parsed[str(name)] = (low, high, num_bins)
    return parsed


def _validate_backend_numbers(
    timeout: int,
    weight: float,
    max_retries: int,
    tier: str,
    cost_weight: float,
) -> None:
    """Validates numeric and tier constraints on LLMBackendConfig fields."""
    if timeout <= 0:
        raise exceptions.ConfigError(
            f"llm.timeout_seconds must be positive: {timeout=}"
        )
    if weight < 0:
        raise exceptions.ConfigError(
            f"llm.weight must be non-negative: {weight=}"
        )
    if max_retries < 0:
        raise exceptions.ConfigError(
            f"llm.max_retries must be non-negative: {max_retries=}"
        )
    if tier not in _VALID_LLM_TIERS:
        raise exceptions.ConfigError(
            f"llm.tier must be one of {sorted(_VALID_LLM_TIERS)}, got {tier!r}."
        )
    if cost_weight <= 0.0:
        raise exceptions.ConfigError(
            f"llm.cost_weight must be > 0.0: {cost_weight=}"
        )


def _validate_evolution_budgets(config: EvolutionConfig) -> None:
    """Validates worker and stopping-budget constraints on EvolutionConfig."""
    if config.max_iterations is not None and config.max_iterations < 0:
        raise exceptions.ConfigError(
            "evolution.max_iterations must be >= 0: "
            f"max_iterations={config.max_iterations!r}"
        )
    if config.max_workers < 1:
        raise exceptions.ConfigError(
            f"evolution.max_workers must be >= 1: "
            f"max_workers={config.max_workers!r}"
        )
    if (
        config.max_wall_time_seconds is not None
        and config.max_wall_time_seconds <= 0.0
    ):
        raise exceptions.ConfigError(
            "evolution.max_wall_time_seconds must be > 0.0: "
            f"max_wall_time_seconds={config.max_wall_time_seconds!r}"
        )
    if (
        config.max_stagnant_iterations is not None
        and config.max_stagnant_iterations < 1
    ):
        raise exceptions.ConfigError(
            "evolution.max_stagnant_iterations must be >= 1: "
            f"max_stagnant_iterations={config.max_stagnant_iterations!r}"
        )


def _validate_evolution_routing(config: EvolutionConfig) -> None:
    """Validates ensemble routing and prompt constraints on EvolutionConfig."""
    if config.ensemble_strategy not in _VALID_ENSEMBLE_STRATEGIES:
        raise exceptions.ConfigError(
            f"evolution.ensemble_strategy must be one of "
            f"{sorted(_VALID_ENSEMBLE_STRATEGIES)}, "
            f"got {config.ensemble_strategy!r}."
        )
    if not (0.0 < config.ucb_discount <= 1.0):
        raise exceptions.ConfigError(
            "evolution.ucb_discount must be in (0.0, 1.0]: "
            f"ucb_discount={config.ucb_discount!r}"
        )
    if config.stagnation_escalation_steps < 1:
        raise exceptions.ConfigError(
            "evolution.stagnation_escalation_steps must be >= 1: "
            f"stagnation_escalation_steps="
            f"{config.stagnation_escalation_steps!r}"
        )
    if config.frontier_cadence < 0:
        raise exceptions.ConfigError(
            "evolution.frontier_cadence must be >= 0: "
            f"frontier_cadence={config.frontier_cadence!r}"
        )
    if config.prompt_style not in _VALID_PROMPT_STYLES:
        raise exceptions.ConfigError(
            f"evolution.prompt_style must be one of "
            f"{sorted(_VALID_PROMPT_STYLES)}, got {config.prompt_style!r}."
        )


def _parse_ensemble_configs(raw: Any) -> list[LLMBackendConfig]:
    """Parses and validates a list of ensemble backend configurations."""
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise exceptions.ConfigError(
            "'llm_ensemble' must be a list of backend configs."
        )
    ensemble: list[LLMBackendConfig] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            raise exceptions.ConfigError(
                "Each entry in 'llm_ensemble' must be a mapping."
            )
        ensemble.append(LLMBackendConfig.from_dict(entry))
    return ensemble


def _require_non_empty_str(data: Mapping[str, Any], field_name: str) -> str:
    """Extracts a required non-empty string field from a config mapping."""
    value = data.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise exceptions.ConfigError(
            f"Task configuration requires a non-empty string {field_name!r}."
        )
    return value


def _optional_str_list(raw: Any, field_name: str) -> list[str] | None:
    """Validates an optional string list, preserving None."""
    return None if raw is None else _parse_str_list(raw, field_name)


def _normalize_effort(value: Any) -> str | None:
    """Normalizes and validates an optional LLM reasoning effort level.

    Treats ``None``, empty strings, and ``"default"`` as ``None`` (meaning the
    backend should omit the effort flag and use the vendor's native default).

    Args:
      value: Raw effort setting from user input or config data.

    Returns:
      Normalized lowercase effort string or ``None``.

    Raises:
      ConfigError: If ``value`` is not a recognized effort level.
    """
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if not normalized or normalized == "default":
        return None
    if normalized not in _VALID_EFFORTS:
        raise exceptions.ConfigError(
            f"llm.effort must be 'default' or one of "
            f"{sorted(_VALID_EFFORTS)}, got {value!r}."
        )
    return normalized


def _optional_str(value: Any) -> str | None:
    """Converts a value to str unless it is None."""
    return None if value is None else str(value)


def _optional_int(value: Any) -> int | None:
    """Converts a value to int unless it is None."""
    return None if value is None else int(value)


def _optional_float(value: Any) -> float | None:
    """Converts a value to float unless it is None."""
    return None if value is None else float(value)


def _resolve_relative_path(raw_path: str, base_dir: pathlib.Path) -> str:
    """Resolves a relative path against ``base_dir``."""
    candidate = pathlib.Path(raw_path)
    if candidate.is_absolute():
        return str(candidate)
    return str((base_dir / candidate).resolve())


@dataclasses.dataclass
class LLMBackendConfig:
    """Configuration for a single LLM mutation backend.

    Attributes:
      backend: Backend kind (``"agy"``, ``"claude"``, ``"codex"``,
        ``"openai"``, or ``"mock"``).
      name: Optional human-readable identifier for logging and ensemble routing.
      executable: Override binary path for CLI-based backends.
      model: Optional model identifier forwarded to the backend.
      effort: Optional reasoning effort level (e.g., ``"low"`` to ``"max"``).
      timeout_seconds: Subprocess or HTTP timeout in seconds.
      use_json_schema: Whether to request structured JSON mutation output.
      extra_args: Additional CLI flags appended to the command.
      command_template: Optional custom CLI argument template with placeholders.
      api_base: Base URL for OpenAI-compatible HTTP endpoints.
      api_key_env: Environment variable holding the API key for HTTP backends.
      weight: Relative sampling weight when used in an ensemble.
      max_retries: Maximum retry attempts on transient or rate-limit errors.
      retry_base_delay_seconds: Initial exponential backoff delay in seconds.
      retry_max_delay_seconds: Upper bound on retry backoff delay in seconds.
      mock_responses: Deterministic response list used by the mock backend.
      system_prompt: Optional custom system prompt overriding the default
        pure-mutator system instructions for supported backends.
      isolate_harness: Whether CLI backends strip parent-agent nesting env
        vars and disable tools, MCP servers, and project instructions.
      tier: Cost/capability tier (``"fast"``, ``"medium"``, or ``"frontier"``)
        used by tiered routing strategies.
      cost_weight: Relative positive call cost weight used by cost-aware
        bandit routing (``> 0.0``).
    """

    backend: str = "agy"
    name: str = ""
    executable: str | None = None
    model: str | None = None
    effort: str | None = None
    timeout_seconds: int = 120
    use_json_schema: bool = False
    extra_args: list[str] = dataclasses.field(default_factory=list)
    command_template: list[str] | None = None
    api_base: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    weight: float = 1.0
    max_retries: int = 3
    retry_base_delay_seconds: float = 2.0
    retry_max_delay_seconds: float = 30.0
    mock_responses: list[str] = dataclasses.field(default_factory=list)
    system_prompt: str | None = None
    isolate_harness: bool = True
    tier: str = "medium"
    cost_weight: float = 1.0

    def __post_init__(self) -> None:
        """Normalizes effort settings on direct dataclass construction."""
        self.effort = _normalize_effort(self.effort)

    def to_dict(self) -> dict[str, Any]:
        """Serializes this backend configuration to a JSON-safe dictionary.

        Returns:
          Dictionary representation of the backend configuration.
        """
        return {
            "backend": self.backend,
            "name": self.name,
            "executable": self.executable,
            "model": self.model,
            "effort": self.effort,
            "timeout_seconds": int(self.timeout_seconds),
            "use_json_schema": bool(self.use_json_schema),
            "extra_args": list(self.extra_args),
            "command_template": (
                None
                if self.command_template is None
                else list(self.command_template)
            ),
            "api_base": self.api_base,
            "api_key_env": self.api_key_env,
            "weight": float(self.weight),
            "max_retries": int(self.max_retries),
            "retry_base_delay_seconds": float(self.retry_base_delay_seconds),
            "retry_max_delay_seconds": float(self.retry_max_delay_seconds),
            "mock_responses": list(self.mock_responses),
            "system_prompt": self.system_prompt,
            "isolate_harness": bool(self.isolate_harness),
            "tier": self.tier,
            "cost_weight": float(self.cost_weight),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LLMBackendConfig:
        """Creates an LLMBackendConfig from a mapping.

        Args:
          data: Configuration mapping.

        Returns:
          Validated :class:`LLMBackendConfig` instance.

        Raises:
          ConfigError: If field types or numeric constraints are invalid.
        """
        timeout = int(data.get("timeout_seconds", 120))
        weight = float(data.get("weight", 1.0))
        max_retries = int(data.get("max_retries", 3))
        tier = str(data.get("tier", "medium"))
        cost_weight = float(data.get("cost_weight", 1.0))
        _validate_backend_numbers(
            timeout, weight, max_retries, tier, cost_weight
        )
        return cls(
            backend=str(data.get("backend", "agy")),
            name=str(data.get("name", "")),
            executable=_optional_str(data.get("executable")),
            model=_optional_str(data.get("model")),
            effort=_normalize_effort(data.get("effort")),
            timeout_seconds=timeout,
            use_json_schema=bool(data.get("use_json_schema", False)),
            extra_args=_parse_str_list(data.get("extra_args"), "extra_args"),
            command_template=_optional_str_list(
                data.get("command_template"), "command_template"
            ),
            api_base=_optional_str(data.get("api_base")),
            api_key_env=str(data.get("api_key_env", "OPENAI_API_KEY")),
            weight=weight,
            max_retries=max_retries,
            retry_base_delay_seconds=float(
                data.get("retry_base_delay_seconds", 2.0)
            ),
            retry_max_delay_seconds=float(
                data.get("retry_max_delay_seconds", 30.0)
            ),
            mock_responses=_parse_str_list(
                data.get("mock_responses"), "mock_responses"
            ),
            system_prompt=_optional_str(data.get("system_prompt")),
            isolate_harness=bool(data.get("isolate_harness", True)),
            tier=tier,
            cost_weight=cost_weight,
        )


@dataclasses.dataclass
class ArchiveConfig:
    """Configuration for the evolutionary island and MAP-Elites archive.

    Attributes:
      num_islands: Number of semi-isolated evolutionary islands.
      island_capacity: Maximum number of programs retained per island.
      num_elites: Number of top programs always preserved per island.
      num_inspirations: Number of inspiration programs included in prompts.
      elite_sample_prob: Probability of sampling from elites vs full island.
      softmax_temperature: Softmax sampling temperature over scores.
      migration_interval: Accepted additions between ring migrations.
      feature_bins: MAP-Elites grid specs mapping feature names to
        ``(low, high, num_bins)``.
      selection_strategy: Parent selection policy (``"softmax"``, ``"puct"``,
        or ``"hybrid"``).
      puct_c: Exploration constant for ERA PUCT tree search (``>= 0.0``).
      puct_backprop_on_failure: Whether failed expansions increment ancestor
        visit counts to discourage repeatedly expanding dead-end parents.
    """

    num_islands: int = 3
    island_capacity: int = 32
    num_elites: int = 3
    num_inspirations: int = 2
    elite_sample_prob: float = 0.5
    softmax_temperature: float = 0.15
    migration_interval: int = 15
    feature_bins: dict[str, tuple[float, float, int]] = dataclasses.field(
        default_factory=dict
    )
    selection_strategy: str = "softmax"
    puct_c: float = 1.0
    puct_backprop_on_failure: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serializes this archive configuration to a JSON-safe dictionary.

        Returns:
          Dictionary representation of the archive configuration.
        """
        return {
            "num_islands": int(self.num_islands),
            "island_capacity": int(self.island_capacity),
            "num_elites": int(self.num_elites),
            "num_inspirations": int(self.num_inspirations),
            "elite_sample_prob": float(self.elite_sample_prob),
            "softmax_temperature": float(self.softmax_temperature),
            "migration_interval": int(self.migration_interval),
            "feature_bins": {
                key: [float(low), float(high), int(bins)]
                for key, (low, high, bins) in self.feature_bins.items()
            },
            "selection_strategy": self.selection_strategy,
            "puct_c": float(self.puct_c),
            "puct_backprop_on_failure": bool(self.puct_backprop_on_failure),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArchiveConfig:
        """Creates an ArchiveConfig from a mapping.

        Args:
          data: Configuration mapping.

        Returns:
          Validated :class:`ArchiveConfig` instance.

        Raises:
          ConfigError: If archive hyperparameters are out of range.
        """
        num_islands = int(data.get("num_islands", 3))
        island_capacity = int(data.get("island_capacity", 32))
        selection_strategy = str(data.get("selection_strategy", "softmax"))
        puct_c = float(data.get("puct_c", 1.0))
        if num_islands < 1:
            raise exceptions.ConfigError(
                f"archive.num_islands must be >= 1: {num_islands=}"
            )
        if island_capacity < 1:
            raise exceptions.ConfigError(
                f"archive.island_capacity must be >= 1: {island_capacity=}"
            )
        if selection_strategy not in _VALID_SELECTION_STRATEGIES:
            raise exceptions.ConfigError(
                f"archive.selection_strategy must be one of "
                f"{sorted(_VALID_SELECTION_STRATEGIES)}, "
                f"got {selection_strategy!r}."
            )
        if puct_c < 0.0:
            raise exceptions.ConfigError(
                f"archive.puct_c must be >= 0.0: {puct_c=}"
            )
        return cls(
            num_islands=num_islands,
            island_capacity=island_capacity,
            num_elites=int(data.get("num_elites", 3)),
            num_inspirations=int(data.get("num_inspirations", 2)),
            elite_sample_prob=float(data.get("elite_sample_prob", 0.5)),
            softmax_temperature=float(data.get("softmax_temperature", 0.15)),
            migration_interval=int(data.get("migration_interval", 15)),
            feature_bins=_parse_feature_bins(data.get("feature_bins")),
            selection_strategy=selection_strategy,
            puct_c=puct_c,
            puct_backprop_on_failure=bool(
                data.get("puct_backprop_on_failure", True)
            ),
        )


@dataclasses.dataclass
class EvaluatorConfig:
    """Configuration for the isolated subprocess evaluator.

    Attributes:
      evaluator_path: Path to the task's evaluator Python script.
      mode: Evaluation contract (``"auto"``, ``"function"``, or ``"cli"``).
      python_bin: Optional Python interpreter path (e.g., GPU venv Python).
      timeout_seconds: Hard wall-clock timeout per evaluation in seconds.
      env: Extra environment variables injected into every evaluation.
      worker_envs: Per-worker environment overrides indexed by worker slot
        (e.g., ``[{"CUDA_VISIBLE_DEVICES": "0"}, ...]``).
    """

    evaluator_path: str = "evaluator.py"
    mode: str = "auto"
    python_bin: str | None = None
    timeout_seconds: float = 60.0
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    worker_envs: list[dict[str, str]] = dataclasses.field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serializes this evaluator configuration to a JSON-safe dictionary.

        Returns:
          Dictionary representation of the evaluator configuration.
        """
        return {
            "evaluator_path": self.evaluator_path,
            "mode": self.mode,
            "python_bin": self.python_bin,
            "timeout_seconds": float(self.timeout_seconds),
            "env": dict(self.env),
            "worker_envs": [dict(entry) for entry in self.worker_envs],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvaluatorConfig:
        """Creates an EvaluatorConfig from a mapping.

        Args:
          data: Configuration mapping.

        Returns:
          Validated :class:`EvaluatorConfig` instance.

        Raises:
          ConfigError: If mode, timeout, or environment specs are invalid.
        """
        mode = str(data.get("mode", "auto"))
        if mode not in _VALID_EVALUATOR_MODES:
            raise exceptions.ConfigError(
                f"evaluator.mode must be one of "
                f"{sorted(_VALID_EVALUATOR_MODES)}, got {mode!r}."
            )
        timeout = float(data.get("timeout_seconds", 60.0))
        if timeout <= 0:
            raise exceptions.ConfigError(
                f"evaluator.timeout_seconds must be positive: {timeout=}"
            )
        raw_worker_envs = data.get("worker_envs")
        worker_envs: list[dict[str, str]] = []
        if raw_worker_envs is not None:
            if not isinstance(raw_worker_envs, (list, tuple)):
                raise exceptions.ConfigError(
                    "evaluator.worker_envs must be a list of mappings."
                )
            worker_envs = [
                _parse_str_mapping(entry, "evaluator.worker_envs")
                for entry in raw_worker_envs
            ]
        return cls(
            evaluator_path=str(data.get("evaluator_path", "evaluator.py")),
            mode=mode,
            python_bin=_optional_str(data.get("python_bin")),
            timeout_seconds=timeout,
            env=_parse_str_mapping(data.get("env"), "evaluator.env"),
            worker_envs=worker_envs,
        )


@dataclasses.dataclass
class EvolutionConfig:
    """Top-level evolutionary loop hyperparameters.

    Attributes:
      max_iterations: Total mutation iterations to execute, or None for no
        fixed iteration cap.
      max_workers: Number of concurrent evaluation workers.
      seed: Master pseudorandom seed for reproducible runs.
      evolve_entire_file: Whether the full source file is mutable rather than
        only ``# EVOLVE-BLOCK-START`` / ``# EVOLVE-BLOCK-END`` regions.
      ensemble_strategy: Backend selection policy (``"weighted"``, ``"ucb1"``,
        ``"discounted_ucb"``, or ``"tiered"``).
      ucb_exploration: Exploration constant for UCB bandit selection.
      max_wall_time_seconds: Optional wall-clock runtime budget in seconds.
      target_score: Optional score threshold for early stopping once reached.
      max_stagnant_iterations: Optional limit on consecutive iterations without
        a new global best before stopping early.
      ucb_discount: Discount factor in ``(0.0, 1.0]`` for ``discounted_ucb``.
      stagnation_escalation_steps: Consecutive stagnant iterations before
        escalating tiers in ``tiered`` routing.
      frontier_cadence: Periodic interval for frontier-tier calls in ``tiered``
        routing (``0`` disables periodic frontier calls).
      prompt_style: Mutation prompt format (``"alphaevolve"``,
        ``"era_plan_rewrite"``, or ``"hybrid"``).
    """

    max_iterations: int | None = 50
    max_workers: int = 1
    seed: int = 42
    evolve_entire_file: bool = False
    ensemble_strategy: str = "weighted"
    ucb_exploration: float = 1.4
    max_wall_time_seconds: float | None = None
    target_score: float | None = None
    max_stagnant_iterations: int | None = None
    ucb_discount: float = 0.9
    stagnation_escalation_steps: int = 4
    frontier_cadence: int = 10
    prompt_style: str = "alphaevolve"

    def to_dict(self) -> dict[str, Any]:
        """Serializes this evolution configuration to a JSON-safe dictionary.

        Returns:
          Dictionary representation of the evolution configuration.
        """
        return {
            "max_iterations": (
                None
                if self.max_iterations is None
                else int(self.max_iterations)
            ),
            "max_workers": int(self.max_workers),
            "seed": int(self.seed),
            "evolve_entire_file": bool(self.evolve_entire_file),
            "ensemble_strategy": self.ensemble_strategy,
            "ucb_exploration": float(self.ucb_exploration),
            "max_wall_time_seconds": (
                None
                if self.max_wall_time_seconds is None
                else float(self.max_wall_time_seconds)
            ),
            "target_score": (
                None if self.target_score is None else float(self.target_score)
            ),
            "max_stagnant_iterations": (
                None
                if self.max_stagnant_iterations is None
                else int(self.max_stagnant_iterations)
            ),
            "ucb_discount": float(self.ucb_discount),
            "stagnation_escalation_steps": int(
                self.stagnation_escalation_steps
            ),
            "frontier_cadence": int(self.frontier_cadence),
            "prompt_style": self.prompt_style,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvolutionConfig:
        """Creates an EvolutionConfig from a mapping.

        Args:
          data: Configuration mapping.

        Returns:
          Validated :class:`EvolutionConfig` instance.

        Raises:
          ConfigError: If budget, worker, or routing settings are invalid.
        """
        raw_max_iter = (
            data["max_iterations"] if "max_iterations" in data else 50
        )
        config = cls(
            max_iterations=_optional_int(raw_max_iter),
            max_workers=int(data.get("max_workers", 1)),
            seed=int(data.get("seed", 42)),
            evolve_entire_file=bool(data.get("evolve_entire_file", False)),
            ensemble_strategy=str(data.get("ensemble_strategy", "weighted")),
            ucb_exploration=float(data.get("ucb_exploration", 1.4)),
            max_wall_time_seconds=_optional_float(
                data.get("max_wall_time_seconds")
            ),
            target_score=_optional_float(data.get("target_score")),
            max_stagnant_iterations=_optional_int(
                data.get("max_stagnant_iterations")
            ),
            ucb_discount=float(data.get("ucb_discount", 0.9)),
            stagnation_escalation_steps=int(
                data.get("stagnation_escalation_steps", 4)
            ),
            frontier_cadence=int(data.get("frontier_cadence", 10)),
            prompt_style=str(data.get("prompt_style", "alphaevolve")),
        )
        _validate_evolution_budgets(config)
        _validate_evolution_routing(config)
        return config


@dataclasses.dataclass
class TaskConfig:
    """Complete configuration for an evolutionary optimization task.

    Attributes:
      name: Unique human-readable task name.
      problem_description: Natural-language problem statement shown to LLMs.
      seed_program_path: Path to the initial seed Python program.
      task_dir: Directory containing the task assets and configuration.
      llm: Default single LLM backend configuration.
      llm_ensemble: Optional list of backend configurations for ensemble runs.
      archive: Evolutionary archive configuration.
      evaluator: Subprocess evaluator configuration.
      evolution: Evolutionary loop configuration.
      research_ideas: Optional list of domain hypotheses to seed exploration.
    """

    name: str
    problem_description: str
    seed_program_path: str = "seed_program.py"
    task_dir: str = ""
    llm: LLMBackendConfig = dataclasses.field(default_factory=LLMBackendConfig)
    llm_ensemble: list[LLMBackendConfig] = dataclasses.field(
        default_factory=list
    )
    archive: ArchiveConfig = dataclasses.field(default_factory=ArchiveConfig)
    evaluator: EvaluatorConfig = dataclasses.field(
        default_factory=EvaluatorConfig
    )
    evolution: EvolutionConfig = dataclasses.field(
        default_factory=EvolutionConfig
    )
    research_ideas: list[str] = dataclasses.field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serializes this task configuration to a JSON-safe dictionary.

        Returns:
          Dictionary representation of the full task configuration.
        """
        return {
            "name": self.name,
            "problem_description": self.problem_description,
            "seed_program_path": self.seed_program_path,
            "task_dir": self.task_dir,
            "llm": self.llm.to_dict(),
            "llm_ensemble": [entry.to_dict() for entry in self.llm_ensemble],
            "archive": self.archive.to_dict(),
            "evaluator": self.evaluator.to_dict(),
            "evolution": self.evolution.to_dict(),
            "research_ideas": list(self.research_ideas),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskConfig:
        """Reconstructs a TaskConfig from a mapping.

        Args:
          data: Configuration mapping parsed from YAML or JSON.

        Returns:
          Validated :class:`TaskConfig` instance.

        Raises:
          ConfigError: If required fields are missing or nested sections are
            malformed.
        """
        name = _require_non_empty_str(data, "name")
        problem_description = _require_non_empty_str(
            data, "problem_description"
        )
        llm_raw = data.get("llm")
        archive_raw = data.get("archive")
        evaluator_raw = data.get("evaluator")
        evolution_raw = data.get("evolution")
        return cls(
            name=name.strip(),
            problem_description=problem_description,
            seed_program_path=str(
                data.get("seed_program_path", "seed_program.py")
            ),
            task_dir=str(data.get("task_dir", "")),
            llm=(
                LLMBackendConfig.from_dict(llm_raw)
                if isinstance(llm_raw, Mapping)
                else LLMBackendConfig()
            ),
            llm_ensemble=_parse_ensemble_configs(data.get("llm_ensemble")),
            archive=(
                ArchiveConfig.from_dict(archive_raw)
                if isinstance(archive_raw, Mapping)
                else ArchiveConfig()
            ),
            evaluator=(
                EvaluatorConfig.from_dict(evaluator_raw)
                if isinstance(evaluator_raw, Mapping)
                else EvaluatorConfig()
            ),
            evolution=(
                EvolutionConfig.from_dict(evolution_raw)
                if isinstance(evolution_raw, Mapping)
                else EvolutionConfig()
            ),
            research_ideas=_parse_str_list(
                data.get("research_ideas"), "research_ideas"
            ),
        )


def _locate_config_file(
    task_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Resolves a task path to ``(config_file, task_dir)``.

    Args:
      task_path: Directory containing ``config.yaml`` or direct YAML file path.

    Returns:
      Tuple ``(config_file, task_dir)`` of resolved absolute paths.

    Raises:
      ConfigError: If the target file or directory does not exist.
    """
    resolved = pathlib.Path(task_path).resolve()
    if resolved.is_dir():
        for filename in ("config.yaml", "config.yml"):
            candidate = resolved / filename
            if candidate.is_file():
                return candidate, resolved
        raise exceptions.ConfigError(
            f"No config.yaml found in task directory: {resolved}"
        )
    if resolved.is_file():
        return resolved, resolved.parent
    raise exceptions.ConfigError(f"Task path does not exist: {task_path}")


def load_task_config(task_path: pathlib.Path) -> TaskConfig:
    """Loads a TaskConfig from a task directory or YAML configuration file.

    Relative ``seed_program_path`` and ``evaluator.evaluator_path`` entries are
    resolved against ``task_dir``.

    Args:
      task_path: Path to a task directory containing ``config.yaml`` or a
        direct path to a ``.yaml`` configuration file.

    Returns:
      A validated :class:`TaskConfig` with resolved paths.

    Raises:
      ConfigError: If the file cannot be read, YAML parsing fails, or the
        configuration schema is invalid.
    """
    config_file, default_task_dir = _locate_config_file(task_path)
    try:
        raw_text = config_file.read_text(encoding="utf-8")
        loaded = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as error:
        raise exceptions.ConfigError(
            f"Failed to load task configuration {config_file}: {error}"
        ) from error
    if not isinstance(loaded, Mapping):
        raise exceptions.ConfigError(
            f"Task configuration must be a YAML mapping: {config_file}"
        )
    task_config = TaskConfig.from_dict(loaded)
    if task_config.task_dir:
        resolved_dir = pathlib.Path(
            _resolve_relative_path(task_config.task_dir, default_task_dir)
        )
    else:
        resolved_dir = default_task_dir
    task_config.task_dir = str(resolved_dir)
    task_config.seed_program_path = _resolve_relative_path(
        task_config.seed_program_path, resolved_dir
    )
    task_config.evaluator.evaluator_path = _resolve_relative_path(
        task_config.evaluator.evaluator_path, resolved_dir
    )
    return task_config
