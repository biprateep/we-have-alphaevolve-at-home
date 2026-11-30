# Copyright 2026 Local AlphaEvolve Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Pluggable CLI-first and HTTP LLM backend layer for Local AlphaEvolve."""

import dataclasses

from local_alphaevolve import config
from local_alphaevolve import exceptions
from local_alphaevolve.llm import base
from local_alphaevolve.llm import cli_engines
from local_alphaevolve.llm import discovery
from local_alphaevolve.llm import ensemble
from local_alphaevolve.llm import mock_engine
from local_alphaevolve.llm import openai_engine

MUTATION_JSON_SCHEMA = base.MUTATION_JSON_SCHEMA
PURE_MUTATOR_SYSTEM_PROMPT = base.PURE_MUTATOR_SYSTEM_PROMPT
RoutingContext = base.RoutingContext
LLMEngine = base.LLMEngine
BaseCLIEngine = cli_engines.BaseCLIEngine
AgyCLIEngine = cli_engines.AgyCLIEngine
ClaudeCLIEngine = cli_engines.ClaudeCLIEngine
CodexCLIEngine = cli_engines.CodexCLIEngine
build_sanitized_env = cli_engines.build_sanitized_env
extract_cli_response_text = cli_engines.extract_cli_response_text
ModelInfo = discovery.ModelInfo
VALID_EFFORTS = discovery.VALID_EFFORTS
discover_agy_models = discovery.discover_agy_models
discover_claude_models = discovery.discover_claude_models
discover_codex_models = discovery.discover_codex_models
discover_models = discovery.discover_models
discover_openai_models = discovery.discover_openai_models
model_id_encodes_effort = discovery.model_id_encodes_effort
parse_agy_models_output = discovery.parse_agy_models_output
recommended_timeout_for_effort = discovery.recommended_timeout_for_effort
resolve_effort_for_backend = discovery.resolve_effort_for_backend
OpenAICompatibleEngine = openai_engine.OpenAICompatibleEngine
MockLLMEngine = mock_engine.MockLLMEngine
EnsembleArm = ensemble.EnsembleArm
EnsembleLLMEngine = ensemble.EnsembleLLMEngine

__all__ = [
    "AgyCLIEngine",
    "BaseCLIEngine",
    "ClaudeCLIEngine",
    "CodexCLIEngine",
    "EnsembleArm",
    "EnsembleLLMEngine",
    "LLMEngine",
    "MUTATION_JSON_SCHEMA",
    "MockLLMEngine",
    "ModelInfo",
    "OpenAICompatibleEngine",
    "PURE_MUTATOR_SYSTEM_PROMPT",
    "RoutingContext",
    "VALID_EFFORTS",
    "build_sanitized_env",
    "create_engine",
    "create_single_engine",
    "discover_agy_models",
    "discover_claude_models",
    "discover_codex_models",
    "discover_models",
    "discover_openai_models",
    "extract_cli_response_text",
    "model_id_encodes_effort",
    "parse_agy_models_output",
    "recommended_timeout_for_effort",
    "resolve_effort_for_backend",
]


def create_single_engine(
    backend_config: config.LLMBackendConfig,
    seed: int = 42,
) -> base.LLMEngine:
    """Instantiates one concrete LLM engine from its backend configuration.

    Args:
      backend_config: Backend configuration specifying ``backend`` and options.
      seed: Random seed passed to engines with randomized retry jitter.

    Returns:
      An initialized ``LLMEngine`` instance.

    Raises:
      exceptions.ConfigError: If ``backend_config.backend`` is unsupported.
    """
    backend = backend_config.backend.strip().lower()
    if backend == "agy":
        return cli_engines.AgyCLIEngine(backend_config, seed=seed)
    if backend == "claude":
        return cli_engines.ClaudeCLIEngine(backend_config, seed=seed)
    if backend == "codex":
        return cli_engines.CodexCLIEngine(backend_config, seed=seed)
    if backend in {"openai", "openai_compatible", "vllm", "ollama"}:
        return openai_engine.OpenAICompatibleEngine(backend_config, seed=seed)
    if backend == "mock":
        return mock_engine.MockLLMEngine(backend_config=backend_config)
    raise exceptions.ConfigError(
        f"Unsupported LLM backend: {backend_config.backend!r}"
    )


def create_engine(
    task_config: config.TaskConfig,
    seed: int = 42,
) -> base.LLMEngine:
    """Creates the configured single LLM engine or multi-backend ensemble.

    Returns an ``EnsembleLLMEngine`` when ``task_config.llm_ensemble`` is
    non-empty, and otherwise builds a single engine from ``task_config.llm``.

    Args:
      task_config: Loaded task configuration.
      seed: Random seed used for ensemble selection and retry jitter.

    Returns:
      The configured ``LLMEngine`` instance.

    Raises:
      exceptions.ConfigError: If any configured backend name is unsupported or
        ensemble configuration is invalid.
    """
    if not task_config.llm_ensemble:
        return create_single_engine(task_config.llm, seed=seed)

    arms: list[ensemble.EnsembleArm] = []
    seen_names: set[str] = set()
    for index, member_config in enumerate(task_config.llm_ensemble):
        engine = create_single_engine(member_config, seed=seed + index)
        if engine.name in seen_names:
            deduped_name = f"{engine.name}_{index}"
            updated_config = dataclasses.replace(
                member_config, name=deduped_name
            )
            engine = create_single_engine(updated_config, seed=seed + index)
        seen_names.add(engine.name)
        arms.append(
            ensemble.EnsembleArm(
                engine=engine,
                weight=member_config.weight,
                tier=member_config.tier,
                cost_weight=member_config.cost_weight,
            )
        )

    evolution_cfg = task_config.evolution
    try:
        return ensemble.EnsembleLLMEngine(
            entries=arms,
            strategy=evolution_cfg.ensemble_strategy,
            ucb_exploration=evolution_cfg.ucb_exploration,
            seed=seed,
            ucb_discount=evolution_cfg.ucb_discount,
            stagnation_escalation_steps=(
                evolution_cfg.stagnation_escalation_steps
            ),
            frontier_cadence=evolution_cfg.frontier_cadence,
        )
    except ValueError as error:
        raise exceptions.ConfigError(str(error)) from error
