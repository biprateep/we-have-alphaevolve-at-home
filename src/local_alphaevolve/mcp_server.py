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

"""MCP server and CLI JSON bridge for algo-evolve (local-alphaevolve).

Exposes the core evolutionary workflow over two identical interfaces:

  algo-evolve-mcp                      # MCP stdio server (needs ``mcp``)
  algo-evolve-mcp call <tool> '<json>' # CLI JSON mode (no ``mcp`` needed)

All tool handlers are plain module-level functions returning JSON-serializable
dictionaries so coding agents and tests can invoke them directly.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
import importlib
import json
import math
import os
import pathlib
import shutil
import sys
import tempfile
import time
from typing import Any

import yaml

import local_alphaevolve
from local_alphaevolve import archive
from local_alphaevolve import config
from local_alphaevolve import controller
from local_alphaevolve import evaluator as evaluator_module
from local_alphaevolve import exceptions
from local_alphaevolve import models
from local_alphaevolve import patching
from local_alphaevolve import profiles
from local_alphaevolve import storage
from local_alphaevolve.llm import discovery

_CLI_BACKENDS = ("agy", "claude", "codex")
_ALL_BACKENDS = ("agy", "claude", "codex", "openai", "mock")
_VALID_EFFORTS = frozenset(
    {
        "default",
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
        "ultra",
    }
)
_VALID_ENSEMBLE_STRATEGIES = frozenset(
    {"weighted", "ucb1", "discounted_ucb", "tiered"}
)
_VALID_SELECTION_STRATEGIES = frozenset({"softmax", "puct", "hybrid"})
_VALID_PROMPT_STYLES = frozenset({"alphaevolve", "era_plan_rewrite", "hybrid"})
_DIAGNOSTICS_EXCERPT_CHARS = 400
_SLOW_EVAL_THRESHOLD_SECONDS = 5.0
_MAX_DISCOVERED_MENU_MODELS = 6
_QUESTION_ORDER: tuple[str, ...] = (
    "saved_profile",
    "backend_mode",
    "routing_and_effort",
    "schema_and_isolation",
    "model_selection",
    "effort_level",
    "ensemble_model_mapping",
    "stopping_budget",
    "search_and_concurrency",
    "early_stop_guardrails",
)
_HARNESS_RENDERING_HINTS: dict[str, dict[str, str]] = {
    "antigravity": {
        "tool": "ask_question",
        "notes": (
            "Ask Round 1 (backend/profile), Round 2 (live model & effort), "
            "then Round 3 (budget/search) with (Recommended) first; accept "
            "Other for custom overrides."
        ),
    },
    "claude": {
        "tool": "AskUserQuestion",
        "notes": (
            "Ask Rounds 1 -> 2 -> 3 sequentially; map each question's options "
            "directly and pass custom text to configure_task overrides."
        ),
    },
    "codex": {
        "tool": "request_user_input",
        "notes": (
            "Ask Rounds 1 -> 2 -> 3 with (Recommended) first; forward custom "
            "answers to configure_task overrides."
        ),
    },
    "fallback": {
        "tool": "markdown_list",
        "notes": (
            "Render numbered multiple-choice options per round with "
            "(Recommended) first and accept custom key=value overrides."
        ),
    },
}


def _sanitize_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Converts a response mapping into a strict JSON-safe dictionary."""
    sanitized = models.sanitize_json_value(dict(payload))
    if isinstance(sanitized, dict):
        return sanitized
    return {"ok": False, "error": "Failed to sanitize response payload."}


def _detect_cli_backends() -> dict[str, dict[str, Any]]:
    """Checks PATH for supported local coding-agent CLI executables."""
    detected: dict[str, dict[str, Any]] = {}
    for backend_name in _CLI_BACKENDS:
        executable_path = shutil.which(backend_name)
        detected[backend_name] = {
            "type": "cli",
            "available": executable_path is not None,
            "path": executable_path,
        }
    detected["openai"] = {"type": "http", "available": True, "path": None}
    detected["mock"] = {"type": "mock", "available": True, "path": None}
    return detected


def _mcp_package_available() -> bool:
    """Returns True when an ``mcp`` server SDK can be imported."""
    for module_name, attr_name in (
        ("mcp.server", "MCPServer"),
        ("mcp.server.fastmcp", "FastMCP"),
    ):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if hasattr(module, attr_name):
            return True
    return False


def _default_output_dir(
    task_name: str,
    task_path: pathlib.Path,
) -> pathlib.Path:
    """Builds a timestamped default run directory next to the task."""
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    safe_name = "".join(
        ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in task_name
    )
    base_dir = task_path if task_path.is_dir() else task_path.parent
    return base_dir / "runs" / f"{safe_name}_{stamp}"


def _resolve_seed_path(task_config: config.TaskConfig) -> pathlib.Path:
    """Resolves the seed program path from a task configuration."""
    seed_path = pathlib.Path(task_config.seed_program_path)
    if not seed_path.is_absolute() and not seed_path.exists():
        if task_config.task_dir:
            seed_path = pathlib.Path(task_config.task_dir) / seed_path
    return seed_path


def _normalize_effort_input(effort: str | None) -> str | None:
    """Validates an effort string and maps ``default`` to None."""
    if effort is None:
        return None
    normalized = effort.strip().lower()
    if not normalized or normalized == "default":
        return None
    if normalized not in _VALID_EFFORTS:
        raise exceptions.ConfigError(
            f"Unsupported effort {effort!r}; expected one of "
            f"{', '.join(sorted(_VALID_EFFORTS))}."
        )
    return normalized


def _apply_llm_overrides(
    task_config: config.TaskConfig,
    *,
    backend: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    use_json_schema: bool | None = None,
    api_base: str | None = None,
    mock_responses: Sequence[str] | None = None,
) -> None:
    """Applies optional LLM backend overrides onto ``task_config``."""
    if backend is not None:
        if backend not in _ALL_BACKENDS:
            raise exceptions.ConfigError(
                f"Unsupported backend {backend!r}; expected one of "
                f"{', '.join(_ALL_BACKENDS)}."
            )
        task_config.llm.backend = backend
        if task_config.llm_ensemble:
            task_config.llm_ensemble = []
    if model is not None:
        task_config.llm.model = model
        for member in task_config.llm_ensemble:
            member.model = model
    if effort is not None:
        normalized_effort = _normalize_effort_input(effort)
        task_config.llm.effort = normalized_effort
        for member in task_config.llm_ensemble:
            member.effort = normalized_effort
    if api_base is not None:
        task_config.llm.api_base = api_base
    if use_json_schema is not None:
        task_config.llm.use_json_schema = use_json_schema
    if mock_responses is not None:
        task_config.llm.mock_responses = list(mock_responses)


def _apply_era_overrides(
    task_config: config.TaskConfig,
    *,
    research_ideas: Sequence[str] | None = None,
    selection_strategy: str | None = None,
    prompt_style: str | None = None,
) -> None:
    """Applies optional ERA search, prompt, and idea overrides."""
    if selection_strategy is not None:
        if selection_strategy not in _VALID_SELECTION_STRATEGIES:
            valid = ", ".join(sorted(_VALID_SELECTION_STRATEGIES))
            raise exceptions.ConfigError(
                f"Unsupported selection_strategy {selection_strategy!r}; "
                f"expected one of {valid}."
            )
        task_config.archive.selection_strategy = selection_strategy
    if prompt_style is not None:
        if prompt_style not in _VALID_PROMPT_STYLES:
            valid = ", ".join(sorted(_VALID_PROMPT_STYLES))
            raise exceptions.ConfigError(
                f"Unsupported prompt_style {prompt_style!r}; "
                f"expected one of {valid}."
            )
        task_config.evolution.prompt_style = prompt_style
    if research_ideas is not None:
        task_config.research_ideas = [
            str(idea).strip() for idea in research_ideas if str(idea).strip()
        ]


def _apply_budget_overrides(
    evolution_cfg: config.EvolutionConfig,
    *,
    max_wall_time_seconds: float | None = None,
    target_score: float | None = None,
    max_stagnant_iterations: int | None = None,
    ensemble_strategy: str | None = None,
) -> None:
    """Applies flexible budget and routing overrides to ``EvolutionConfig``."""
    if max_wall_time_seconds is not None:
        if (
            not math.isfinite(max_wall_time_seconds)
            or max_wall_time_seconds <= 0.0
        ):
            raise exceptions.ConfigError(
                "max_wall_time_seconds must be a finite positive number: "
                f"{max_wall_time_seconds=}"
            )
        evolution_cfg.max_wall_time_seconds = float(max_wall_time_seconds)
    if target_score is not None:
        if not math.isfinite(target_score):
            raise exceptions.ConfigError(
                f"target_score must be finite: {target_score=}"
            )
        evolution_cfg.target_score = float(target_score)
    if max_stagnant_iterations is not None:
        if max_stagnant_iterations < 1:
            raise exceptions.ConfigError(
                "max_stagnant_iterations must be at least 1: "
                f"{max_stagnant_iterations=}"
            )
        evolution_cfg.max_stagnant_iterations = max_stagnant_iterations
    if ensemble_strategy is not None:
        if ensemble_strategy not in _VALID_ENSEMBLE_STRATEGIES:
            strategies = ", ".join(sorted(_VALID_ENSEMBLE_STRATEGIES))
            raise exceptions.ConfigError(
                f"Unsupported ensemble_strategy {ensemble_strategy!r}; "
                f"expected one of {strategies}."
            )
        evolution_cfg.ensemble_strategy = ensemble_strategy


def _apply_evolution_overrides(
    task_config: config.TaskConfig,
    *,
    workers: int | None = None,
    seed: int | None = None,
    iterations: int | None = None,
    unlimited: bool = False,
    max_wall_time_seconds: float | None = None,
    target_score: float | None = None,
    max_stagnant_iterations: int | None = None,
    ensemble_strategy: str | None = None,
    is_resume: bool = False,
) -> None:
    """Applies optional search loop and budget overrides to ``task_config``."""
    if workers is not None:
        if workers < 1:
            raise exceptions.ConfigError(
                f"workers must be at least 1: {workers=}"
            )
        task_config.evolution.max_workers = workers
    if seed is not None and not is_resume:
        task_config.evolution.seed = seed
    if unlimited and not is_resume:
        task_config.evolution.max_iterations = None
    elif iterations is not None and not is_resume:
        if iterations < 0:
            raise exceptions.ConfigError(
                f"iterations must be non-negative: {iterations=}"
            )
        task_config.evolution.max_iterations = iterations
    _apply_budget_overrides(
        task_config.evolution,
        max_wall_time_seconds=max_wall_time_seconds,
        target_score=target_score,
        max_stagnant_iterations=max_stagnant_iterations,
        ensemble_strategy=ensemble_strategy,
    )


def _summarize_candidate(
    candidate: models.ProgramCandidate,
) -> dict[str, Any]:
    """Builds a compact JSON-safe summary dictionary for one candidate."""
    return {
        "program_id": candidate.program_id,
        "score": candidate.eval_result.score,
        "passed": candidate.eval_result.passed,
        "metrics": dict(candidate.eval_result.metrics),
        "features": dict(candidate.eval_result.features),
        "generation": candidate.generation,
        "iteration": candidate.iteration,
        "island_id": candidate.island_id,
        "engine_name": candidate.engine_name,
        "rationale": candidate.rationale,
    }


def _extract_recent_errors(
    traces: Sequence[models.TraceRecord],
    limit: int,
) -> list[dict[str, Any]]:
    """Extracts the most recent failed or errored trace summaries."""
    errors: list[dict[str, Any]] = []
    for record in reversed(traces):
        has_eval_fail = (
            record.eval_result is not None and not record.eval_result.passed
        )
        if not record.error and not has_eval_fail:
            continue
        diagnostics = ""
        if record.eval_result is not None:
            diagnostics = record.eval_result.diagnostics[
                :_DIAGNOSTICS_EXCERPT_CHARS
            ]
        errors.append(
            {
                "iteration": record.iteration,
                "status": record.status,
                "engine_name": record.engine_name,
                "error": record.error,
                "diagnostics": diagnostics,
            }
        )
        if len(errors) >= limit:
            break
    errors.reverse()
    return errors


def _sort_score_key(candidate: models.ProgramCandidate) -> tuple[int, float]:
    """Returns a descending sort key placing finite scores ahead of NaN."""
    score = candidate.eval_result.score
    if math.isnan(score):
        return (0, float("-inf"))
    return (1, score)


def _restore_archive(
    checkpoint: Mapping[str, Any] | None,
    task_config: config.TaskConfig,
) -> archive.ProgramArchive | None:
    """Reconstructs a ``ProgramArchive`` from checkpoint state if available."""
    if checkpoint is None:
        return None
    archive_state = checkpoint.get("archive_state")
    if not isinstance(archive_state, Mapping):
        return None
    return archive.ProgramArchive.from_state(archive_state, task_config.archive)


def _validate_scaffold_inputs(
    *,
    name: str,
    seed_code: str,
    evaluator_code: str,
    backend: str,
    effort: str | None,
    max_iterations: int,
    max_workers: int,
    timeout_seconds: float,
    evolve_entire_file: bool,
    selection_strategy: str | None = None,
    prompt_style: str | None = None,
) -> str | None:
    """Validates scaffold parameters and returns an error string if invalid."""
    if not name.strip():
        return "name must be non-empty."
    if backend not in _ALL_BACKENDS:
        return (
            f"Unsupported backend {backend!r}; expected one of "
            f"{', '.join(_ALL_BACKENDS)}."
        )
    if effort is not None and effort not in _VALID_EFFORTS:
        return (
            f"Unsupported effort {effort!r}; expected one of "
            f"{', '.join(sorted(_VALID_EFFORTS))}."
        )
    if (
        selection_strategy is not None
        and selection_strategy not in _VALID_SELECTION_STRATEGIES
    ):
        return f"Unsupported selection_strategy {selection_strategy!r}."
    if prompt_style is not None and prompt_style not in _VALID_PROMPT_STYLES:
        return f"Unsupported prompt_style {prompt_style!r}."
    if max_iterations < 0 or max_workers < 1 or timeout_seconds <= 0.0:
        return (
            "Invalid numeric limits: require max_iterations >= 0, "
            "max_workers >= 1, and timeout_seconds > 0."
        )
    try:
        patching.validate_python_syntax(seed_code, filename="seed_program.py")
        patching.parse_evolve_blocks(
            seed_code,
            evolve_entire_file=evolve_entire_file,
        )
        patching.validate_python_syntax(evaluator_code, filename="evaluator.py")
    except exceptions.LocalAlphaEvolveError as error:
        return str(error)
    return None


def _build_scaffold_yaml(
    *,
    name: str,
    problem_description: str,
    backend: str,
    model: str | None,
    effort: str | None,
    max_iterations: int,
    max_workers: int,
    timeout_seconds: float,
    evolve_entire_file: bool,
    research_ideas: Sequence[str] | None = None,
    selection_strategy: str | None = None,
    prompt_style: str | None = None,
) -> str:
    """Builds the YAML configuration text for a scaffolded task."""
    llm_settings: dict[str, Any] = {"backend": backend}
    if model is not None:
        llm_settings["model"] = model
    normalized_effort = _normalize_effort_input(effort)
    if normalized_effort is not None:
        llm_settings["effort"] = normalized_effort
    evolution_settings: dict[str, Any] = {
        "max_iterations": int(max_iterations),
        "max_workers": int(max_workers),
        "evolve_entire_file": bool(evolve_entire_file),
    }
    if prompt_style is not None:
        evolution_settings["prompt_style"] = prompt_style
    yaml_payload: dict[str, Any] = {
        "name": name.strip(),
        "problem_description": problem_description.strip(),
        "seed_program_path": "seed_program.py",
        "llm": llm_settings,
        "evaluator": {
            "evaluator_path": "evaluator.py",
            "mode": "auto",
            "timeout_seconds": float(timeout_seconds),
        },
        "evolution": evolution_settings,
    }
    if selection_strategy is not None:
        yaml_payload["archive"] = {"selection_strategy": selection_strategy}
    if research_ideas:
        yaml_payload["research_ideas"] = [
            str(idea).strip() for idea in research_ideas if str(idea).strip()
        ]
    return yaml.safe_dump(yaml_payload, sort_keys=False)


def _build_evolution_response(
    evo_controller: controller.EvolutionController,
    run_path: pathlib.Path,
) -> dict[str, Any]:
    """Builds the standardized response payload after run or resume."""
    summary = evo_controller.get_summary()
    traces = evo_controller.storage.read_traces()
    pareto = [
        _summarize_candidate(candidate)
        for candidate in evo_controller.archive.get_pareto_front()
    ]
    return _sanitize_payload(
        {
            "ok": True,
            "run_dir": str(run_path),
            "summary": summary,
            "best_program_path": summary.get("best_program_path"),
            "pareto_front": pareto,
            "recent_errors": _extract_recent_errors(traces, limit=5),
        }
    )


def _summarize_archive_state(
    restored_archive: archive.ProgramArchive | None,
    top_k: int,
) -> dict[str, Any]:
    """Extracts archive size, best metrics, Pareto front, and top candidates."""
    if restored_archive is None:
        return {
            "archive_size": 0,
            "pareto_front_size": 0,
            "best_program_id": None,
            "best_score": float("-inf"),
            "best_metrics": {},
            "pareto_front": [],
            "top_candidates": [],
        }
    best = restored_archive.get_best()
    pareto_summary = [
        _summarize_candidate(candidate)
        for candidate in restored_archive.get_pareto_front()
    ]
    ranked = sorted(
        restored_archive.get_all_candidates(),
        key=_sort_score_key,
        reverse=True,
    )
    return {
        "archive_size": restored_archive.size,
        "pareto_front_size": len(pareto_summary),
        "best_program_id": best.program_id if best is not None else None,
        "best_score": (
            best.eval_result.score if best is not None else float("-inf")
        ),
        "best_metrics": (
            dict(best.eval_result.metrics) if best is not None else {}
        ),
        "pareto_front": pareto_summary,
        "top_candidates": [
            _summarize_candidate(candidate)
            for candidate in ranked[: max(0, top_k)]
        ],
    }


def _format_best_candidate(
    task_name: str,
    best: models.ProgramCandidate,
    best_path: pathlib.Path,
) -> dict[str, Any]:
    """Builds the ``get_best_program`` response for an archive candidate."""
    return _sanitize_payload(
        {
            "ok": True,
            "task_name": task_name,
            "program_id": best.program_id,
            "score": best.eval_result.score,
            "passed": best.eval_result.passed,
            "metrics": dict(best.eval_result.metrics),
            "features": dict(best.eval_result.features),
            "diagnostics": best.eval_result.diagnostics,
            "rationale": best.rationale,
            "iteration": best.iteration,
            "generation": best.generation,
            "engine_name": best.engine_name,
            "best_program_path": str(best_path) if best_path.exists() else None,
            "code": best.code,
        }
    )


def _write_scaffold_files(
    target_dir: pathlib.Path,
    seed_code: str,
    evaluator_code: str,
    config_text: str,
    overwrite: bool,
) -> dict[str, Any]:
    """Writes scaffold files to disk and returns the tool response payload."""
    seed_path = target_dir / "seed_program.py"
    evaluator_path = target_dir / "evaluator.py"
    config_path = target_dir / "config.yaml"
    existing = [
        str(path)
        for path in (seed_path, evaluator_path, config_path)
        if path.exists()
    ]
    if existing and not overwrite:
        return _sanitize_payload(
            {
                "ok": False,
                "error": (
                    "Refusing to overwrite existing task files without "
                    f"overwrite=True: {', '.join(existing)}"
                ),
            }
        )
    target_dir.mkdir(parents=True, exist_ok=True)
    seed_text = seed_code if seed_code.endswith("\n") else f"{seed_code}\n"
    eval_text = (
        evaluator_code
        if evaluator_code.endswith("\n")
        else f"{evaluator_code}\n"
    )
    seed_path.write_text(seed_text, encoding="utf-8")
    evaluator_path.write_text(eval_text, encoding="utf-8")
    config_path.write_text(config_text, encoding="utf-8")
    loaded = config.load_task_config(target_dir)
    return _sanitize_payload(
        {
            "ok": True,
            "task_dir": str(target_dir),
            "task_name": loaded.name,
            "seed_program_path": str(seed_path),
            "evaluator_path": str(evaluator_path),
            "config_path": str(config_path),
            "backend": loaded.llm.backend,
        }
    )


def _load_run_artifacts(
    run_path: pathlib.Path,
) -> tuple[config.TaskConfig, dict[str, Any] | None, list[models.TraceRecord]]:
    """Loads task config, checkpoint, and trace records for a run directory."""
    run_storage = storage.RunStorage(run_path)
    task_config = run_storage.load_task_config()
    checkpoint = run_storage.load_checkpoint()
    traces = run_storage.read_traces()
    return (task_config, checkpoint, traces)


def _fallback_best_response(
    task_name: str,
    best_path: pathlib.Path,
) -> dict[str, Any]:
    """Builds a fallback response from ``best_program.py`` on disk."""
    return _sanitize_payload(
        {
            "ok": True,
            "task_name": task_name,
            "program_id": None,
            "score": float("-inf"),
            "passed": False,
            "metrics": {},
            "features": {},
            "diagnostics": "",
            "rationale": "",
            "iteration": 0,
            "generation": 0,
            "engine_name": "",
            "best_program_path": str(best_path),
            "code": best_path.read_text(encoding="utf-8"),
        }
    )


def _run_seed_evaluation(
    task_config: config.TaskConfig,
    task_path: pathlib.Path,
    seed_path: pathlib.Path,
    seed_code: str,
    blocks: Sequence[patching.EvolveBlock],
    worker_index: int,
) -> dict[str, Any]:
    """Executes the 1-shot seed evaluation and formats validation output."""
    resolved_dir = (
        pathlib.Path(task_config.task_dir)
        if task_config.task_dir
        else task_path.parent
    )
    evaluator = evaluator_module.SubprocessEvaluator(
        task_config.evaluator,
        task_dir=resolved_dir,
    )
    eval_result = evaluator.evaluate(seed_code, worker_index=worker_index)
    return _sanitize_payload(
        {
            "ok": eval_result.passed,
            "stage": "evaluation",
            "task_name": task_config.name,
            "seed_program_path": str(seed_path),
            "evaluator_path": task_config.evaluator.evaluator_path,
            "syntax_valid": True,
            "evolve_block_count": len(blocks),
            "mutable_block_count": sum(1 for blk in blocks if blk.is_mutable),
            "eval_result": eval_result.to_dict(),
            "error": eval_result.error,
        }
    )


def list_backends() -> dict[str, Any]:
    """Detects available local CLI backends and built-in adapters.

    Returns:
      Dictionary reporting detected executables for ``agy``, ``claude``, and
      ``codex`` plus built-in ``openai`` and ``mock`` adapters.
    """
    backends = _detect_cli_backends()
    available_cli = [
        name for name in _CLI_BACKENDS if backends[name]["available"]
    ]
    recommended = available_cli[0] if available_cli else "openai"
    return _sanitize_payload(
        {
            "ok": True,
            "backends": backends,
            "available_cli_backends": available_cli,
            "recommended_backend": recommended,
        }
    )


def _detect_outer_harness() -> str | None:
    """Infers the outer coding-agent harness from environment variable keys."""
    for key in os.environ:
        if key == "CLAUDECODE" or key.startswith("CLAUDE_CODE_"):
            return "claude"
    for key in os.environ:
        if key.startswith(("ANTIGRAVITY_", "AGY_")):
            return "agy"
    for key in os.environ:
        if key in ("CODEX_THREAD_ID", "CODEX_CI") or key.startswith(
            "CODEX_SANDBOX"
        ):
            return "codex"
    return None


def ping() -> dict[str, Any]:
    """Performs a liveness and environment check for local-alphaevolve.

    Returns:
      Dictionary with server metadata, Python version, ``mcp`` SDK
      availability, outer harness detection, nested isolation status, and
      detected CLI backends.
    """
    backend_info = list_backends()
    return _sanitize_payload(
        {
            "ok": True,
            "server": "algo-evolve",
            "version": local_alphaevolve.__version__,
            "python": sys.version.split()[0],
            "mcp_installed": _mcp_package_available(),
            "detected_outer_harness": _detect_outer_harness(),
            "nested_isolation": True,
            "backends": backend_info["backends"],
            "available_cli_backends": backend_info["available_cli_backends"],
            "recommended_backend": backend_info["recommended_backend"],
        }
    )


def list_models(
    backend: str | None = None,
    api_base: str | None = None,
) -> dict[str, Any]:
    """Discovers live models, supported efforts, and vendor defaults.

    Args:
      backend: Optional single backend filter (``agy``, ``claude``, ``codex``,
        or ``openai``). Discovers across all supported backends when omitted.
      api_base: Optional OpenAI-compatible API base URL for ``/models`` lookup.

    Returns:
      Dictionary containing ``ok``, ``backend_filter``, ``api_base``, and
      ``models`` mapping each backend name to serialized ``ModelInfo`` entries.
    """
    try:
        discovered = discovery.discover_models(
            backend=backend,
            api_base=api_base,
        )
    except ValueError as error:
        return _sanitize_payload({"ok": False, "error": str(error)})
    serialized = {
        backend_name: [item.to_dict() for item in items]
        for backend_name, items in discovered.items()
    }
    return _sanitize_payload(
        {
            "ok": True,
            "backend_filter": backend,
            "api_base": api_base,
            "models": serialized,
        }
    )


def _save_profile_action(
    profile_name: str,
    profile_data: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validates and persists one saved profile entry."""
    if not isinstance(profile_data, Mapping):
        raise exceptions.ConfigError(
            "profile_data must be a mapping when action is 'save'."
        )
    saved_path = profiles.save_profile(profile_name, profile_data)
    return {
        "ok": True,
        "action": "save",
        "profiles_path": str(saved_path),
        "name": profile_name,
        "profile": dict(profile_data),
    }


def _execute_profile_action(
    action: str,
    name: str | None,
    profile_data: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Executes one validated ``manage_profiles`` CRUD operation."""
    path = profiles.get_profiles_path()
    if action == "list":
        all_profiles = profiles.list_profiles()
        return {
            "ok": True,
            "action": "list",
            "profiles_path": str(path),
            "count": len(all_profiles),
            "profiles": all_profiles,
        }
    if action not in ("show", "save", "delete"):
        raise exceptions.ConfigError(
            f"Unsupported profile action {action!r}; expected one of "
            "list, show, save, delete."
        )
    if not name or not name.strip():
        raise exceptions.ConfigError(
            f"Profile 'name' is required for action {action!r}."
        )
    profile_name = name.strip()
    if action == "save":
        return _save_profile_action(profile_name, profile_data)
    if action == "show":
        return {
            "ok": True,
            "action": "show",
            "profiles_path": str(path),
            "name": profile_name,
            "profile": profiles.load_profile(profile_name),
        }
    return {
        "ok": True,
        "action": "delete",
        "profiles_path": str(path),
        "name": profile_name,
        "deleted": profiles.delete_profile(profile_name),
    }


def manage_profiles(
    action: str,
    name: str | None = None,
    profile_data: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Lists, inspects, saves, or deletes reusable user backend profiles.

    Profiles are persisted atomically in
    ``~/.config/algo-evolve/profiles.yaml`` (or ``ALGO_EVOLVE_PROFILES_PATH``).

    Args:
      action: Operation to perform (``list``, ``show``, ``save``, or
        ``delete``).
      name: Profile name (required for ``show``, ``save``, and ``delete``).
      profile_data: Mapping of backend, ensemble, or search overrides (required
        for ``save``).

    Returns:
      Dictionary with ``ok``, ``action``, ``profiles_path``, and action-specific
      payload fields.
    """
    normalized_action = (
        action.strip().lower() if isinstance(action, str) else ""
    )
    try:
        payload = _execute_profile_action(normalized_action, name, profile_data)
    except (exceptions.LocalAlphaEvolveError, ValueError, OSError) as error:
        return _sanitize_payload({"ok": False, "error": str(error)})
    return _sanitize_payload(payload)


def scaffold_task(
    task_dir: str,
    name: str,
    problem_description: str,
    seed_code: str,
    evaluator_code: str,
    backend: str = "agy",
    model: str | None = None,
    effort: str | None = None,
    max_iterations: int = 20,
    max_workers: int = 1,
    timeout_seconds: float = 60.0,
    evolve_entire_file: bool = False,
    overwrite: bool = False,
    research_ideas: Sequence[str] | None = None,
    selection_strategy: str | None = None,
    prompt_style: str | None = None,
) -> dict[str, Any]:
    """Creates a ready-to-evolve task directory with seed, evaluator, and YAML.

    Args:
      task_dir: Destination directory for ``seed_program.py``,
        ``evaluator.py``, and ``config.yaml``.
      name: Short identifier for the task.
      problem_description: Clear specification of objective, constraints, and
        metrics shown to the LLM mutator.
      seed_code: Initial Python program containing ``# EVOLVE-BLOCK-START`` and
        ``# EVOLVE-BLOCK-END`` markers (unless ``evolve_entire_file=True``).
      evaluator_code: Python evaluator defining ``evaluate(program_path)`` or a
        CLI evaluator script printing JSON.
      backend: Default LLM backend (``agy``, ``claude``, ``codex``, ``openai``,
        or ``mock``).
      model: Optional model identifier override.
      effort: Optional reasoning effort level (e.g., ``high`` for ``agy``).
      max_iterations: Default evolutionary iteration budget (>= 0).
      max_workers: Default parallel worker count (>= 1).
      timeout_seconds: Per-evaluation wall-clock timeout in seconds (> 0).
      evolve_entire_file: Whether the full seed file is mutable without blocks.
      overwrite: Whether to overwrite existing files in ``task_dir``.
      research_ideas: Optional list of ERA research hypotheses to seed early
        branches or break stagnation.
      selection_strategy: Optional archive selection strategy (``softmax``,
        ``puct``, or ``hybrid``).
      prompt_style: Optional prompt style (``alphaevolve``,
        ``era_plan_rewrite``, or ``hybrid``).

    Returns:
      Dictionary indicating success, created file paths, and parsed task
      configuration summary.
    """
    validation_error = _validate_scaffold_inputs(
        name=name,
        seed_code=seed_code,
        evaluator_code=evaluator_code,
        backend=backend,
        effort=effort,
        max_iterations=max_iterations,
        max_workers=max_workers,
        timeout_seconds=timeout_seconds,
        evolve_entire_file=evolve_entire_file,
        selection_strategy=selection_strategy,
        prompt_style=prompt_style,
    )
    if validation_error is not None:
        return _sanitize_payload({"ok": False, "error": validation_error})

    target_dir = pathlib.Path(task_dir).expanduser().resolve()
    config_text = _build_scaffold_yaml(
        name=name,
        problem_description=problem_description,
        backend=backend,
        model=model,
        effort=effort,
        max_iterations=max_iterations,
        max_workers=max_workers,
        timeout_seconds=timeout_seconds,
        evolve_entire_file=evolve_entire_file,
        research_ideas=research_ideas,
        selection_strategy=selection_strategy,
        prompt_style=prompt_style,
    )
    return _write_scaffold_files(
        target_dir, seed_code, evaluator_code, config_text, overwrite
    )


def validate_task(
    task_dir: str,
    worker_index: int = 0,
) -> dict[str, Any]:
    """Validates task config, evolve markers, syntax, and runs a seed eval.

    Args:
      task_dir: Path to a task directory containing ``config.yaml`` or directly
        to a task YAML configuration file.
      worker_index: Worker slot index forwarded to the subprocess evaluator
        for per-worker environment selection.

    Returns:
      Dictionary containing validation stage results and the seed
      ``EvalResult`` dictionary. ``ok`` is True only when configuration,
      markers, syntax, and the 1-shot seed evaluation all pass.
    """
    task_path = pathlib.Path(task_dir).expanduser()
    try:
        task_config = config.load_task_config(task_path)
    except exceptions.LocalAlphaEvolveError as error:
        return _sanitize_payload(
            {"ok": False, "stage": "config", "error": str(error)}
        )

    seed_path = _resolve_seed_path(task_config)
    if not seed_path.is_file():
        return _sanitize_payload(
            {
                "ok": False,
                "stage": "seed_file",
                "error": f"Seed program file not found: {seed_path}",
            }
        )
    seed_code = seed_path.read_text(encoding="utf-8")
    try:
        patching.validate_python_syntax(seed_code, filename=str(seed_path))
        blocks = patching.parse_evolve_blocks(
            seed_code,
            evolve_entire_file=task_config.evolution.evolve_entire_file,
        )
    except exceptions.LocalAlphaEvolveError as error:
        return _sanitize_payload(
            {"ok": False, "stage": "patching", "error": str(error)}
        )

    return _run_seed_evaluation(
        task_config=task_config,
        task_path=task_path,
        seed_path=seed_path,
        seed_code=seed_code,
        blocks=blocks,
        worker_index=worker_index,
    )


def _execute_evolution_run(
    task_config: config.TaskConfig,
    task_path: pathlib.Path,
    output_dir: str | None,
) -> tuple[controller.EvolutionController, pathlib.Path]:
    """Instantiates and runs ``EvolutionController`` for ``task_config``."""
    run_path = (
        pathlib.Path(output_dir).expanduser()
        if output_dir is not None
        else _default_output_dir(task_config.name, task_path)
    )
    evo_controller = controller.EvolutionController(
        task_config=task_config,
        run_dir=run_path,
    )
    evo_controller.run()
    return (evo_controller, run_path)


def run_evolution(
    task_dir: str,
    output_dir: str | None = None,
    iterations: int | None = None,
    backend: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    workers: int | None = None,
    seed: int | None = None,
    use_json_schema: bool | None = None,
    api_base: str | None = None,
    mock_responses: Sequence[str] | None = None,
    unlimited: bool = False,
    max_wall_time_seconds: float | None = None,
    target_score: float | None = None,
    max_stagnant_iterations: int | None = None,
    ensemble_strategy: str | None = None,
    research_ideas: Sequence[str] | None = None,
    selection_strategy: str | None = None,
    prompt_style: str | None = None,
) -> dict[str, Any]:
    """Runs an evolutionary search for a task directory and persists artifacts.

    Args:
      task_dir: Path to a task directory or YAML configuration file.
      output_dir: Optional directory for run artifacts. Defaults to a
        timestamped directory under ``<task_dir>/runs/``.
      iterations: Optional override for total evolutionary iterations.
      backend: Optional LLM backend override (``agy``, ``claude``, ``codex``,
        ``openai``, or ``mock``).
      model: Optional LLM model override.
      effort: Optional reasoning effort level override.
      workers: Optional number of parallel workers.
      seed: Optional random seed for deterministic replay.
      use_json_schema: Optional flag requesting structured JSON output.
      api_base: Optional base URL for the ``openai`` HTTP backend.
      mock_responses: Optional sequence of scripted responses for ``mock`` runs.
      unlimited: If True, removes the fixed iteration cap (``max_iterations``
        becomes None) so wall-time, target-score, or stagnation bounds apply.
      max_wall_time_seconds: Optional cumulative wall-clock budget in seconds.
      target_score: Optional score threshold for early stopping.
      max_stagnant_iterations: Optional consecutive non-improving iteration cap.
      ensemble_strategy: Optional routing strategy (``weighted``, ``ucb1``,
        ``discounted_ucb``, or ``tiered``).
      research_ideas: Optional list of ERA research hypotheses to seed search.
      selection_strategy: Optional archive selection strategy (``softmax``,
        ``puct``, or ``hybrid``).
      prompt_style: Optional prompt style (``alphaevolve``,
        ``era_plan_rewrite``, or ``hybrid``).

    Returns:
      Dictionary containing ``ok``, run summary, ``best_program_path``,
      Pareto front candidates, and recent errors.
    """
    task_path = pathlib.Path(task_dir).expanduser()
    try:
        task_config = config.load_task_config(task_path)
        _apply_llm_overrides(
            task_config,
            backend=backend,
            model=model,
            effort=effort,
            use_json_schema=use_json_schema,
            api_base=api_base,
            mock_responses=mock_responses,
        )
        _apply_evolution_overrides(
            task_config,
            workers=workers,
            seed=seed,
            iterations=iterations,
            unlimited=unlimited,
            max_wall_time_seconds=max_wall_time_seconds,
            target_score=target_score,
            max_stagnant_iterations=max_stagnant_iterations,
            ensemble_strategy=ensemble_strategy,
            is_resume=False,
        )
        _apply_era_overrides(
            task_config,
            research_ideas=research_ideas,
            selection_strategy=selection_strategy,
            prompt_style=prompt_style,
        )
        evo_controller, run_path = _execute_evolution_run(
            task_config, task_path, output_dir
        )
    except (exceptions.LocalAlphaEvolveError, ValueError) as error:
        return _sanitize_payload({"ok": False, "error": str(error)})
    return _build_evolution_response(evo_controller, run_path)


def resume_evolution(
    run_dir: str,
    extra_iterations: int | None = None,
    backend: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    workers: int | None = None,
    use_json_schema: bool | None = None,
    api_base: str | None = None,
    max_wall_time_seconds: float | None = None,
    target_score: float | None = None,
    max_stagnant_iterations: int | None = None,
    ensemble_strategy: str | None = None,
) -> dict[str, Any]:
    """Resumes an existing evolution run from its saved atomic checkpoint.

    Args:
      run_dir: Path to an existing run directory with ``checkpoint.json`` and
        ``task_config.json``.
      extra_iterations: Optional number of additional iterations beyond the
        checkpoint's completed count.
      backend: Optional LLM backend override.
      model: Optional LLM model override.
      effort: Optional reasoning effort level override.
      workers: Optional parallel worker count override.
      use_json_schema: Optional flag requesting structured JSON output.
      api_base: Optional base URL for the ``openai`` HTTP backend.
      max_wall_time_seconds: Optional cumulative wall-clock budget in seconds.
      target_score: Optional score threshold for early stopping.
      max_stagnant_iterations: Optional consecutive non-improving iteration cap.
      ensemble_strategy: Optional routing strategy override.

    Returns:
      Dictionary containing ``ok``, updated run summary, ``best_program_path``,
      Pareto front candidates, and recent errors.
    """
    run_path = pathlib.Path(run_dir).expanduser()
    if not run_path.exists():
        return _sanitize_payload(
            {"ok": False, "error": f"Run directory does not exist: {run_path}"}
        )
    try:
        run_storage = storage.RunStorage(run_path)
        task_config = run_storage.load_task_config()
        _apply_llm_overrides(
            task_config,
            backend=backend,
            model=model,
            effort=effort,
            use_json_schema=use_json_schema,
            api_base=api_base,
        )
        _apply_evolution_overrides(
            task_config,
            workers=workers,
            max_wall_time_seconds=max_wall_time_seconds,
            target_score=target_score,
            max_stagnant_iterations=max_stagnant_iterations,
            ensemble_strategy=ensemble_strategy,
            is_resume=True,
        )
        evo_controller = controller.EvolutionController.resume(
            run_dir=run_path,
            additional_iterations=extra_iterations,
            task_config=task_config,
        )
        evo_controller.run()
    except (exceptions.LocalAlphaEvolveError, ValueError) as error:
        return _sanitize_payload({"ok": False, "error": str(error)})
    return _build_evolution_response(evo_controller, run_path)


def _extract_checkpoint_progress(
    checkpoint: Mapping[str, Any] | None,
    traces: Sequence[models.TraceRecord],
) -> dict[str, Any]:
    """Extracts iteration, budget, and outcome progress from run metadata."""
    if checkpoint is None:
        completed = max(record.iteration for record in traces) if traces else 0
        return {
            "completed_iterations": completed,
            "stop_reason": None,
            "stagnant_iterations": 0,
            "elapsed_wall_time_seconds": 0.0,
            "stats": {},
        }
    return {
        "completed_iterations": max(
            0, int(checkpoint.get("next_iteration", 1)) - 1
        ),
        "stop_reason": checkpoint.get("stop_reason"),
        "stagnant_iterations": int(checkpoint.get("stagnant_iterations", 0)),
        "elapsed_wall_time_seconds": float(
            checkpoint.get("elapsed_wall_time_seconds", 0.0)
        ),
        "stats": dict(checkpoint.get("stats", {})),
    }


def _finalize_engine_bucket(
    bucket: Mapping[str, Any],
) -> dict[str, float | int | None]:
    """Converts one accumulated trace bucket into a performance summary."""
    calls = int(bucket["calls"])
    total_lat = float(bucket["total_latency"])
    avg_lat = total_lat / calls if calls else 0.0
    reward_sum = float(bucket["reward_sum"])
    mean_reward = reward_sum / calls if calls else 0.0
    rpm = reward_sum / (total_lat / 60.0) if total_lat > 0.0 else None
    best = float(bucket["best_score"])
    return {
        "calls": calls,
        "evaluated": int(bucket["evaluated"]),
        "accepted": int(bucket["accepted"]),
        "errors": int(bucket["errors"]),
        "avg_latency_seconds": avg_lat,
        "total_latency_seconds": total_lat,
        "best_score": best if math.isfinite(best) else None,
        "mean_reward": mean_reward,
        "reward_per_minute": rpm,
    }


def _record_engine_trace(
    bucket: dict[str, Any],
    record: models.TraceRecord,
    running_best: float,
) -> float:
    """Updates one engine telemetry bucket from a trace record."""
    bucket["calls"] += 1
    bucket["total_latency"] += max(
        0.0, float(getattr(record, "latency_seconds", 0.0))
    )
    if record.status in ("llm_error", "patch_error", "syntax_error"):
        bucket["errors"] += 1
        return running_best
    eval_res = record.eval_result
    if eval_res is None:
        return running_best
    bucket["evaluated"] += 1
    if record.status == "accepted":
        bucket["accepted"] += 1
    if eval_res.passed and math.isfinite(eval_res.score):
        bucket["best_score"] = max(bucket["best_score"], eval_res.score)
        improved = (
            not math.isfinite(running_best) or eval_res.score > running_best
        )
        bucket["reward_sum"] += 1.0 if improved else 0.5
        return max(running_best, eval_res.score)
    return running_best


def _fallback_engine_performance(
    traces: Sequence[models.TraceRecord],
) -> dict[str, dict[str, float | int | None]]:
    """Computes per-arm latency and reward-per-minute telemetry from traces."""
    buckets: dict[str, dict[str, Any]] = {}
    running_best = float("-inf")
    for record in traces:
        name = record.engine_name or "unknown"
        bucket = buckets.setdefault(
            name,
            {
                "calls": 0,
                "evaluated": 0,
                "accepted": 0,
                "errors": 0,
                "total_latency": 0.0,
                "best_score": float("-inf"),
                "reward_sum": 0.0,
            },
        )
        running_best = _record_engine_trace(bucket, record, running_best)
    return {
        name: _finalize_engine_bucket(bucket)
        for name, bucket in buckets.items()
    }


def _summarize_engine_performance(
    traces: Sequence[models.TraceRecord],
) -> dict[str, dict[str, float | int | None]]:
    """Delegates per-arm performance telemetry to ``controller`` if present."""
    helper = getattr(controller, "summarize_engine_performance", None)
    if callable(helper):
        result = helper(traces)
        if isinstance(result, Mapping):
            return dict(result)
    return _fallback_engine_performance(traces)


def inspect_run(
    run_dir: str,
    top_k: int = 5,
    max_recent_errors: int = 5,
) -> dict[str, Any]:
    """Inspects an active or completed run's stats, Pareto front, and errors.

    Args:
      run_dir: Path to a local-alphaevolve run directory.
      top_k: Maximum number of top-scoring archive candidates to include (>= 0).
      max_recent_errors: Maximum number of recent error traces to include
        (>= 0).

    Returns:
      Dictionary with run statistics, best score and metrics, Pareto front
      summary, top candidates, per-arm ``engine_performance``, recent errors,
      and ``best_program.py`` path.
    """
    run_path = pathlib.Path(run_dir).expanduser()
    if not run_path.exists():
        return _sanitize_payload(
            {"ok": False, "error": f"Run directory does not exist: {run_path}"}
        )
    try:
        task_config, checkpoint, traces = _load_run_artifacts(run_path)
    except (exceptions.LocalAlphaEvolveError, json.JSONDecodeError) as error:
        return _sanitize_payload({"ok": False, "error": str(error)})

    progress = _extract_checkpoint_progress(checkpoint, traces)
    archive_summary = _summarize_archive_state(
        _restore_archive(checkpoint, task_config),
        top_k=top_k,
    )
    best_path = run_path / "best_program.py"
    return _sanitize_payload(
        {
            "ok": True,
            "task_name": task_config.name,
            "run_dir": str(run_path),
            "max_iterations": task_config.evolution.max_iterations,
            "best_program_path": str(best_path) if best_path.exists() else None,
            "engine_performance": _summarize_engine_performance(traces),
            "recent_errors": _extract_recent_errors(
                traces,
                limit=max(0, max_recent_errors),
            ),
            **progress,
            **archive_summary,
        }
    )


def get_best_program(run_dir: str) -> dict[str, Any]:
    """Returns the best evolved program's code, score, metrics, and diagnostics.

    Args:
      run_dir: Path to a local-alphaevolve run directory.

    Returns:
      Dictionary containing ``code``, ``score``, ``metrics``, ``diagnostics``,
      ``features``, ``rationale``, and ``best_program_path``.
    """
    run_path = pathlib.Path(run_dir).expanduser()
    if not run_path.exists():
        return _sanitize_payload(
            {"ok": False, "error": f"Run directory does not exist: {run_path}"}
        )
    try:
        task_config, checkpoint, _ = _load_run_artifacts(run_path)
    except (exceptions.LocalAlphaEvolveError, json.JSONDecodeError) as error:
        return _sanitize_payload({"ok": False, "error": str(error)})

    restored_archive = _restore_archive(checkpoint, task_config)
    best = restored_archive.get_best() if restored_archive is not None else None
    best_path = run_path / "best_program.py"
    if best is not None:
        return _format_best_candidate(task_config.name, best, best_path)
    if best_path.is_file():
        return _fallback_best_response(task_config.name, best_path)
    return _sanitize_payload(
        {
            "ok": False,
            "error": f"No best program found in run directory: {run_path}",
        }
    )


def _atomic_write_text(target_path: pathlib.Path, content: str) -> None:
    """Atomically writes UTF-8 text to ``target_path`` via temp file rename."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except OSError:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _make_option(
    option_id: str,
    label: str,
    description: str,
    config_patch: Mapping[str, Any],
    *,
    recommended: bool = False,
) -> dict[str, Any]:
    """Builds a single harness-neutral questionnaire option dictionary."""
    prefix = "(Recommended) "
    full_label = (
        label
        if not recommended or label.startswith(prefix)
        else f"{prefix}{label}"
    )
    return {
        "id": option_id,
        "label": full_label,
        "description": description,
        "recommended": recommended,
        "config_patch": copy.deepcopy(dict(config_patch)),
    }


def _make_ensemble_arm(
    backend: str,
    tier: str,
    effort: str,
    weight: float,
    cost_weight: float,
) -> dict[str, Any]:
    """Constructs one isolated LLM ensemble arm dictionary."""
    return {
        "backend": backend,
        "name": f"{backend}_{tier}",
        "effort": effort,
        "tier": tier,
        "weight": weight,
        "cost_weight": cost_weight,
        "isolate_harness": True,
    }


def _build_cross_cli_ensemble(
    available_cli: Sequence[str],
) -> list[dict[str, Any]]:
    """Constructs a fast/medium/frontier ensemble across installed CLIs."""
    if len(available_cli) >= 3:
        return [
            _make_ensemble_arm(available_cli[0], "fast", "low", 0.5, 0.5),
            _make_ensemble_arm(available_cli[1], "medium", "medium", 0.3, 1.0),
            _make_ensemble_arm(available_cli[2], "frontier", "high", 0.2, 2.0),
        ]
    first, second = available_cli[0], available_cli[1]
    return [
        _make_ensemble_arm(first, "fast", "low", 0.55, 0.5),
        _make_ensemble_arm(second, "medium", "medium", 0.3, 1.0),
        _make_ensemble_arm(first, "frontier", "high", 0.15, 2.0),
    ]


def _make_single_cli_option(
    cli_name: str,
    *,
    recommended: bool,
) -> dict[str, Any]:
    """Builds a single-CLI ``backend_mode`` option."""
    effort = "low" if cli_name == "agy" else "medium"
    return _make_option(
        f"single_{cli_name}",
        f"Single CLI: {cli_name}",
        f"Run all mutations through the installed {cli_name} CLI "
        f"(default effort: {effort}).",
        {
            "llm": {
                "backend": cli_name,
                "effort": effort,
                "isolate_harness": True,
            },
            "llm_ensemble": [],
        },
        recommended=recommended,
    )


def _make_local_openai_option(*, recommended: bool) -> dict[str, Any]:
    """Builds the local OpenAI-compatible ``backend_mode`` option."""
    return _make_option(
        "local_openai",
        "Local OpenAI-compatible (vLLM/Ollama)",
        "Connect to a local HTTP endpoint via llm.api_base.",
        {
            "llm": {
                "backend": "openai",
                "api_base": "http://localhost:8000/v1",
                "isolate_harness": True,
            },
            "llm_ensemble": [],
        },
        recommended=recommended,
    )


def _build_backend_mode_options(
    available_cli: Sequence[str],
) -> list[dict[str, Any]]:
    """Builds Round 1 ``backend_mode`` options from detected CLIs."""
    options: list[dict[str, Any]] = []
    if len(available_cli) >= 2:
        joined = " + ".join(available_cli)
        options.append(
            _make_option(
                "cross_cli_ensemble",
                f"Cross-CLI Tiered Ensemble ({joined})",
                "Combines installed CLIs across fast, medium, and frontier "
                "tiers for diverse mutations.",
                {
                    "llm": {
                        "backend": available_cli[0],
                        "effort": "low",
                        "isolate_harness": True,
                    },
                    "llm_ensemble": _build_cross_cli_ensemble(available_cli),
                },
                recommended=True,
            )
        )
    for cli_name in available_cli:
        options.append(
            _make_single_cli_option(
                cli_name, recommended=(len(available_cli) == 1)
            )
        )
    options.append(_make_local_openai_option(recommended=(not available_cli)))
    return options


def _build_single_effort_options(
    balanced_effort: str,
    *,
    recommend_balanced: bool,
) -> list[dict[str, Any]]:
    """Builds single-backend effort presets for ``routing_and_effort``."""
    return [
        _make_option(
            "single_balanced",
            f"Single-backend Balanced (effort: {balanced_effort})",
            "Balanced reasoning effort (low for fast agy, medium for "
            "claude/codex).",
            {
                "llm": {"effort": balanced_effort},
                "evolution": {"ensemble_strategy": "weighted"},
            },
            recommended=recommend_balanced,
        ),
        _make_option(
            "single_fast",
            "Single-backend Fast (effort: low)",
            "Fastest iteration turnaround with low reasoning effort.",
            {
                "llm": {"effort": "low"},
                "evolution": {"ensemble_strategy": "weighted"},
            },
        ),
        _make_option(
            "single_deep",
            "Single-backend Deep (effort: high)",
            "Higher reasoning effort per call for hard algorithmic jumps.",
            {
                "llm": {"effort": "high"},
                "evolution": {"ensemble_strategy": "weighted"},
            },
        ),
    ]


def _build_routing_options(
    available_cli: Sequence[str],
) -> list[dict[str, Any]]:
    """Builds Round 1 ``routing_and_effort`` options."""
    has_ensemble = len(available_cli) >= 2
    balanced_effort = "low" if list(available_cli) == ["agy"] else "medium"
    options = [
        _make_option(
            "tiered_escalation",
            "Tiered auto-escalation (fast -> medium -> frontier)",
            "Starts fast and escalates on stagnation or failure streaks, "
            "with periodic frontier checks.",
            {
                "evolution": {
                    "ensemble_strategy": "tiered",
                    "stagnation_escalation_steps": 4,
                    "frontier_cadence": 10,
                }
            },
            recommended=has_ensemble,
        ),
        _make_option(
            "discounted_ucb",
            "Discounted cost-aware UCB (discounted_ucb)",
            "Non-stationary bandit weighting reward per sqrt(cost_weight).",
            {
                "evolution": {
                    "ensemble_strategy": "discounted_ucb",
                    "ucb_discount": 0.9,
                }
            },
        ),
        *_build_single_effort_options(
            balanced_effort, recommend_balanced=not has_ensemble
        ),
    ]
    options.sort(key=lambda item: not item["recommended"])
    return options


def _build_schema_options() -> list[dict[str, Any]]:
    """Builds Round 1 ``schema_and_isolation`` options."""
    return [
        _make_option(
            "pure_api_diff",
            "Pure-API isolation + SEARCH/REPLACE diffs",
            "Strips parent harness env/tools (isolate_harness=true) with "
            "flexible SEARCH/REPLACE blocks.",
            {"llm": {"isolate_harness": True, "use_json_schema": False}},
            recommended=True,
        ),
        _make_option(
            "pure_api_json_schema",
            "Pure-API isolation + strict JSON schema",
            "Enforces structured JSON mutation output alongside full "
            "harness isolation.",
            {"llm": {"isolate_harness": True, "use_json_schema": True}},
        ),
        _make_option(
            "custom_model_endpoint",
            "Custom model or endpoint (supply overrides)",
            "Keeps pure-API isolation; pass llm.model or llm.api_base via "
            "configure_task overrides.",
            {"llm": {"isolate_harness": True}},
        ),
    ]


def _safe_list_profiles() -> dict[str, dict[str, Any]]:
    """Loads saved user profiles, returning an empty mapping on error."""
    try:
        return profiles.list_profiles()
    except (exceptions.ConfigError, OSError):
        return {}


def _describe_profile(profile_data: Mapping[str, Any]) -> str:
    """Produces a concise one-line description of a saved profile."""
    raw_ensemble = profile_data.get("llm_ensemble")
    if isinstance(raw_ensemble, Sequence) and not isinstance(raw_ensemble, str):
        if raw_ensemble:
            arms = ", ".join(
                str(arm.get("backend", "llm"))
                for arm in raw_ensemble
                if isinstance(arm, Mapping)
            )
            return f"Saved ensemble ({len(raw_ensemble)} arms: {arms})."
    raw_llm = profile_data.get("llm")
    llm_map = raw_llm if isinstance(raw_llm, Mapping) else profile_data
    backend = llm_map.get("backend", "default")
    model = llm_map.get("model") or "vendor default"
    effort = llm_map.get("effort") or "vendor default"
    return f"Saved profile: backend={backend}, model={model}, effort={effort}."


def _build_saved_profile_question(
    saved_profiles: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Builds the Round 1 saved-profile selection question."""
    options = [
        _make_option(
            "configure_fresh",
            "Configure fresh backend & model",
            "Choose backends, live models, and effort levels interactively.",
            {},
            recommended=True,
        )
    ]
    for name, data in saved_profiles.items():
        options.append(
            _make_option(
                f"profile:{name}",
                f"Saved profile: {name}",
                _describe_profile(data),
                {},
            )
        )
    return {
        "id": "saved_profile",
        "question": "Start from a saved profile or configure fresh?",
        "options": options,
    }


def _build_round_one(available_cli: Sequence[str]) -> dict[str, Any]:
    """Constructs Round 1 (Saved Profile, Backend & Routing) questionnaire."""
    questions: list[dict[str, Any]] = []
    saved_profiles = _safe_list_profiles()
    if saved_profiles:
        questions.append(_build_saved_profile_question(saved_profiles))
    questions.extend(
        [
            {
                "id": "backend_mode",
                "question": "Which LLM backend or ensemble should mutate code?",
                "options": _build_backend_mode_options(available_cli),
            },
            {
                "id": "routing_and_effort",
                "question": "Which routing strategy and reasoning effort?",
                "options": _build_routing_options(available_cli),
            },
            {
                "id": "schema_and_isolation",
                "question": "Which output format and isolation mode?",
                "options": _build_schema_options(),
            },
        ]
    )
    return {
        "round": 1,
        "id": "backend_routing",
        "title": "Saved Profile, Backend & Routing",
        "questions": questions,
    }


def _discover_for_backends(
    target_backends: Sequence[str],
    api_base: str | None = None,
) -> dict[str, list[discovery.ModelInfo]]:
    """Discovers live models for the requested target backends."""
    discovered: dict[str, list[discovery.ModelInfo]] = {}
    for backend in target_backends:
        key = backend.strip().lower()
        if key not in ("agy", "claude", "codex", "openai"):
            discovered[key] = []
            continue
        try:
            result = discovery.discover_models(backend=key, api_base=api_base)
        except ValueError:
            discovered[key] = []
            continue
        discovered[key] = list(result.get(key, ()))
    return discovered


def _collect_supported_efforts(
    backend: str,
    model_infos: Sequence[discovery.ModelInfo],
) -> tuple[str, ...]:
    """Collects canonical supported effort levels for one backend."""
    order = (
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
        "ultra",
    )
    seen: set[str] = set()
    for info in model_infos:
        for effort in info.supported_efforts:
            seen.add(effort.strip().lower())
    if not seen:
        if backend in ("agy", "claude"):
            return ("low", "medium", "high", "xhigh", "max")
        if backend == "codex":
            return ("minimal", "low", "medium", "high", "xhigh")
        return ()
    return tuple(level for level in order if level in seen)


def _format_model_option(
    backend: str,
    info: discovery.ModelInfo,
) -> dict[str, Any]:
    """Builds a single Round 2 model choice from a discovered ``ModelInfo``."""
    label = (
        info.display_name
        if info.model_id in info.display_name
        else f"{info.display_name} ({info.model_id})"
    )
    default_eff = info.default_effort or "vendor default"
    parts = [
        f"model_id={info.model_id}",
        f"default_effort={default_eff}",
        f"source={info.source}",
    ]
    if info.supported_efforts:
        parts.append(f"efforts={','.join(info.supported_efforts)}")
    option = _make_option(
        f"model:{info.model_id}",
        label,
        "; ".join(parts),
        {"llm": {"backend": backend, "model": info.model_id}},
    )
    if info.effort_variants:
        option["effort_variants"] = dict(info.effort_variants)
    return option


def _build_single_backend_model_options(
    backend: str,
    model_infos: Sequence[discovery.ModelInfo],
) -> list[dict[str, Any]]:
    """Builds Round 2 live model options for a single backend."""
    user_default = next(
        (info for info in model_infos if info.is_user_default), None
    )
    default_note = (
        f"Active CLI default: {user_default.model_id} "
        f"(source={user_default.source})."
        if user_default is not None
        else f"Uses {backend}'s active vendor/CLI default model."
    )
    options = [
        _make_option(
            "vendor_default",
            "Use vendor/CLI default",
            default_note,
            {"llm": {"backend": backend, "model": None}},
            recommended=True,
        )
    ]
    added = 0
    for info in model_infos:
        if info.model_id == "default":
            continue
        options.append(_format_model_option(backend, info))
        added += 1
        if added >= _MAX_DISCOVERED_MENU_MODELS:
            break
    return options


def _build_single_backend_effort_options(
    backend: str,
    model_infos: Sequence[discovery.ModelInfo],
) -> list[dict[str, Any]]:
    """Builds Round 2 effort options filtered to the backend's capabilities."""
    default_timeout = discovery.recommended_timeout_for_effort(None)
    options = [
        _make_option(
            "effort_default",
            "Vendor default",
            f"Omit effort flag to use vendor default "
            f"(auto timeout: {default_timeout}s).",
            {"llm": {"effort": None}},
            recommended=True,
        )
    ]
    for effort in _collect_supported_efforts(backend, model_infos):
        timeout_s = discovery.recommended_timeout_for_effort(effort)
        options.append(
            _make_option(
                f"effort_{effort}",
                f"{effort} (auto timeout {timeout_s}s)",
                f"Explicit reasoning effort={effort}; auto-scales "
                f"timeout_seconds to {timeout_s}s.",
                {"llm": {"effort": effort}},
            )
        )
    return options


def _pick_model_for_tier(
    model_infos: Sequence[discovery.ModelInfo],
    tier: str,
) -> discovery.ModelInfo | None:
    """Selects the best discovered ``ModelInfo`` matching a routing tier."""
    candidates = [info for info in model_infos if info.model_id != "default"]
    if not candidates:
        return None
    for info in candidates:
        if info.recommended_tier == tier:
            return info
    if tier == "frontier":
        return candidates[0]
    if tier == "fast":
        return candidates[-1]
    return candidates[len(candidates) // 2]


def _build_live_ensemble_arm(
    backend: str,
    tier: str,
    effort: str,
    weight: float,
    cost_weight: float,
    model_infos: Sequence[discovery.ModelInfo],
) -> dict[str, Any]:
    """Builds one concrete ensemble arm from live discovered models."""
    chosen = _pick_model_for_tier(model_infos, tier)
    resolved_eff = discovery.resolve_effort_for_backend(backend, effort)
    timeout_s = discovery.recommended_timeout_for_effort(resolved_eff)
    model_id: str | None = chosen.model_id if chosen is not None else None
    arm_effort: str | None = resolved_eff
    if (
        backend == "agy"
        and chosen is not None
        and resolved_eff is not None
        and resolved_eff in chosen.effort_variants
    ):
        model_id = chosen.effort_variants[resolved_eff]
        arm_effort = None
    return {
        "backend": backend,
        "name": f"{backend}_{tier}",
        "model": model_id,
        "effort": arm_effort,
        "timeout_seconds": timeout_s,
        "tier": tier,
        "weight": weight,
        "cost_weight": cost_weight,
        "isolate_harness": True,
    }


def _build_live_ensemble_arms(
    target_backends: Sequence[str],
    discovered: Mapping[str, Sequence[discovery.ModelInfo]],
) -> list[dict[str, Any]]:
    """Constructs fast/medium/frontier arms from live discovered models."""
    specs = (
        ("fast", "low", 0.5, 0.5),
        ("medium", "medium", 0.3, 1.0),
        ("frontier", "high", 0.2, 2.0),
    )
    arms: list[dict[str, Any]] = []
    for idx, (tier, effort, weight, cost_weight) in enumerate(specs):
        backend = target_backends[idx % len(target_backends)]
        arms.append(
            _build_live_ensemble_arm(
                backend=backend,
                tier=tier,
                effort=effort,
                weight=weight,
                cost_weight=cost_weight,
                model_infos=discovered.get(backend, ()),
            )
        )
    return arms


def _build_default_ensemble_arms(
    target_backends: Sequence[str],
) -> list[dict[str, Any]]:
    """Builds CLI-default ensemble arms leaving model and effort unset."""
    arms = _build_cross_cli_ensemble(target_backends)
    default_timeout = discovery.recommended_timeout_for_effort(None)
    for arm in arms:
        arm["model"] = None
        arm["effort"] = None
        arm["timeout_seconds"] = default_timeout
    return arms


def _build_multi_backend_options(
    target_backends: Sequence[str],
    live_arms: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Builds Round 2 ensemble mapping options from live discovered arms."""
    arm_summary = ", ".join(
        f"{arm['tier']}={arm['backend']}:{arm['model'] or 'default'}"
        f"({arm['effort'] or 'default'})"
        for arm in live_arms
    )
    default_arms = _build_default_ensemble_arms(target_backends)
    return [
        _make_option(
            "live_discovered_ensemble",
            "Live fast/medium/frontier ensemble",
            f"Discovered role mapping: {arm_summary}.",
            {
                "llm": copy.deepcopy(dict(live_arms[0])),
                "llm_ensemble": [copy.deepcopy(dict(a)) for a in live_arms],
            },
            recommended=True,
        ),
        _make_option(
            "cli_default_ensemble",
            "Use each CLI's default model",
            "Leaves model and effort unset so each CLI uses its own active "
            "vendor default.",
            {
                "llm": {
                    "backend": target_backends[0],
                    "model": None,
                    "effort": None,
                    "isolate_harness": True,
                },
                "llm_ensemble": default_arms,
            },
        ),
        _make_option(
            "custom_ensemble_overrides",
            "Custom per-arm models/efforts (supply overrides)",
            "Keep selected backends and pass custom llm_ensemble overrides "
            "via configure_task.",
            {},
        ),
    ]


def _build_multi_backend_round_two(
    target_backends: Sequence[str],
    discovered: Mapping[str, Sequence[discovery.ModelInfo]],
) -> dict[str, Any]:
    """Builds Round 2 live ensemble role-mapping options for multiple CLIs."""
    live_arms = _build_live_ensemble_arms(target_backends, discovered)
    return {
        "round": 2,
        "id": "model_effort",
        "title": "Live Model & Effort Selection",
        "mode": "multi_backend",
        "target_backends": list(target_backends),
        "questions": [
            {
                "id": "ensemble_model_mapping",
                "question": (
                    "How should live models and efforts map across ensemble "
                    "tiers?"
                ),
                "options": _build_multi_backend_options(
                    target_backends, live_arms
                ),
            }
        ],
    }


def _build_round_two_model_effort(
    target_backends: Sequence[str],
    discovered: Mapping[str, Sequence[discovery.ModelInfo]],
) -> dict[str, Any]:
    """Constructs Round 2 (Live Model & Effort Selection) questionnaire."""
    if len(target_backends) > 1:
        return _build_multi_backend_round_two(target_backends, discovered)
    backend = target_backends[0] if target_backends else "openai"
    infos = list(discovered.get(backend, ()))
    return {
        "round": 2,
        "id": "model_effort",
        "title": "Live Model & Effort Selection",
        "mode": "single_backend",
        "target_backends": [backend],
        "questions": [
            {
                "id": "model_selection",
                "question": f"Which live model should {backend} use?",
                "options": _build_single_backend_model_options(backend, infos),
            },
            {
                "id": "effort_level",
                "question": (
                    f"Which reasoning effort level should {backend} use?"
                ),
                "options": _build_single_backend_effort_options(backend, infos),
            },
        ],
    }


def _make_budget_option(
    option_id: str,
    label: str,
    description: str,
    max_iterations: int | None,
    max_wall_time_seconds: float | None,
    *,
    recommended: bool = False,
) -> dict[str, Any]:
    """Builds one ``stopping_budget`` questionnaire option."""
    return _make_option(
        option_id,
        label,
        description,
        {
            "evolution": {
                "max_iterations": max_iterations,
                "max_wall_time_seconds": max_wall_time_seconds,
            }
        },
        recommended=recommended,
    )


def _balanced_budget_option(
    seed_runtime_seconds: float | None,
) -> dict[str, Any]:
    """Builds the speed-adapted ``balanced`` stopping budget option."""
    is_slow = (
        seed_runtime_seconds is not None
        and seed_runtime_seconds > _SLOW_EVAL_THRESHOLD_SECONDS
    )
    iters, mins = (15, 60) if is_slow else (30, 30)
    desc = (
        f"Adapted for slower evaluator ({seed_runtime_seconds:.1f}s/eval): "
        f"{iters} iterations or {mins}m wall-time cap."
        if is_slow and seed_runtime_seconds is not None
        else "30 iterations with a 30m wall-time safety cap."
    )
    return _make_budget_option(
        "balanced",
        f"Balanced ({iters} iters + {mins}m cap)",
        desc,
        iters,
        float(mins * 60),
        recommended=True,
    )


def _build_budget_options(
    seed_runtime_seconds: float | None,
) -> list[dict[str, Any]]:
    """Builds Round 2 ``stopping_budget`` options adapted to eval speed."""
    return [
        _balanced_budget_option(seed_runtime_seconds),
        _make_budget_option(
            "quick_smoke",
            "Quick smoke (10 iters + 10m cap)",
            "Fast diagnostic burst to check mutation quality and metrics.",
            10,
            600.0,
        ),
        _make_budget_option(
            "overnight_wall_time",
            "Overnight wall-time (unlimited iters + 2h cap)",
            "Runs continuously up to 2 hours with atomic checkpointing.",
            None,
            7200.0,
        ),
        _make_budget_option(
            "open_ended",
            "Open-ended (stop on Ctrl-C / target score)",
            "No iteration or wall-time cap; stop cleanly anytime with Ctrl-C.",
            None,
            None,
        ),
    ]


def _build_era_search_options() -> list[dict[str, Any]]:
    """Builds the ERA PUCT and Hybrid search presets for Round 2."""
    return [
        _make_option(
            "hybrid_islands_puct",
            "Hybrid Islands + ERA PUCT",
            "Unifies 3 islands with scale-invariant ERA PUCT backtracking, "
            "cross-branch recombination, and hybrid diff/plan-rewrite prompts.",
            {
                "archive": {
                    "num_islands": 3,
                    "selection_strategy": "hybrid",
                    "puct_c": 1.0,
                },
                "evolution": {"max_workers": 1, "prompt_style": "hybrid"},
            },
            recommended=True,
        ),
        _make_option(
            "era_tree_search",
            "ERA Tree Search (PUCT + Recombination)",
            "Pure ERA Flat UCB/PUCT rank-normalized tree search with "
            "structured explanation/plan/rewrite mutations.",
            {
                "archive": {
                    "num_islands": 1,
                    "selection_strategy": "puct",
                    "puct_c": 1.0,
                },
                "evolution": {
                    "max_workers": 1,
                    "prompt_style": "era_plan_rewrite",
                },
            },
        ),
    ]


def _build_classic_search_options() -> list[dict[str, Any]]:
    """Builds classic AlphaEvolve island, parallel, and greedy presets."""
    return [
        _make_option(
            "balanced_islands",
            "Balanced Islands (3 islands, 1 worker)",
            "Classic AlphaEvolve island softmax preserving diversity.",
            {
                "archive": {"num_islands": 3, "selection_strategy": "softmax"},
                "evolution": {"max_workers": 1, "prompt_style": "alphaevolve"},
            },
        ),
        _make_option(
            "parallel_islands",
            "Parallel Islands (3 islands, 2 workers)",
            "Runs 2 concurrent workers with PUCT virtual-loss coordination.",
            {
                "archive": {"num_islands": 3, "selection_strategy": "hybrid"},
                "evolution": {"max_workers": 2, "prompt_style": "hybrid"},
            },
        ),
    ]


def _build_specialized_search_options() -> list[dict[str, Any]]:
    """Builds high-diversity MAP-Elites and greedy hill-climb presets."""
    return [
        _make_option(
            "high_diversity_map_elites",
            "High-diversity MAP-Elites (5 islands, 1 worker)",
            "Broader exploration with 5 islands and higher softmax "
            "temperature (0.25).",
            {
                "archive": {
                    "num_islands": 5,
                    "softmax_temperature": 0.25,
                    "selection_strategy": "softmax",
                },
                "evolution": {"max_workers": 1},
            },
        ),
        _make_option(
            "fast_greedy",
            "Fast Greedy Hill-Climb (1 island, 1 worker)",
            "Exploits the current elite aggressively (elite_sample_prob=0.8).",
            {
                "archive": {
                    "num_islands": 1,
                    "elite_sample_prob": 0.8,
                    "selection_strategy": "softmax",
                },
                "evolution": {"max_workers": 1},
            },
        ),
    ]


def _build_search_options() -> list[dict[str, Any]]:
    """Builds Round 2 ``search_and_concurrency`` options."""
    return [
        *_build_era_search_options(),
        *_build_classic_search_options(),
        *_build_specialized_search_options(),
    ]


def _build_guardrail_options() -> list[dict[str, Any]]:
    """Builds Round 2 ``early_stop_guardrails`` options."""
    return [
        _make_option(
            "plateau_guard",
            "Plateau guard (stop after 12 stagnant iters)",
            "Stops cleanly after 12 consecutive non-improving iterations.",
            {"evolution": {"max_stagnant_iterations": 12}},
            recommended=True,
        ),
        _make_option(
            "no_plateau_guard",
            "No plateau guard (run full budget)",
            "Never stops early on stagnation; uses full iteration/time budget.",
            {"evolution": {"max_stagnant_iterations": None}},
        ),
        _make_option(
            "target_score_stop",
            "Target score early-stop (supply target_score override)",
            "Stops as soon as best_score >= evolution.target_score.",
            {"evolution": {"max_stagnant_iterations": None}},
        ),
    ]


def _build_round_three(
    seed_runtime_seconds: float | None,
) -> dict[str, Any]:
    """Constructs Round 3 (Budget, Search & Guardrails) questionnaire."""
    return {
        "round": 3,
        "id": "budget_search",
        "title": "AlphaEvolve Budget, Search & Guardrails",
        "questions": [
            {
                "id": "stopping_budget",
                "question": "What stopping budget should govern this run?",
                "options": _build_budget_options(seed_runtime_seconds),
            },
            {
                "id": "search_and_concurrency",
                "question": "How should archive islands and workers be sized?",
                "options": _build_search_options(),
            },
            {
                "id": "early_stop_guardrails",
                "question": "Which early-stop guardrail should apply?",
                "options": _build_guardrail_options(),
            },
        ],
    }


def _resolve_config_yaml_path(
    task_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Returns ``(task_dir, config_yaml_path)`` for a task directory or YAML."""
    resolved = task_path.expanduser().resolve()
    if resolved.is_file():
        return resolved.parent, resolved
    return resolved, resolved / "config.yaml"


def _relative_or_original_path(
    raw_value: Any,
    resolved_value: str,
    task_dir: pathlib.Path,
) -> str:
    """Preserves relative task paths when serializing ``config.yaml``."""
    if isinstance(raw_value, str) and raw_value.strip():
        return raw_value
    candidate = pathlib.Path(resolved_value)
    try:
        return str(candidate.resolve().relative_to(task_dir.resolve()))
    except ValueError:
        return resolved_value


def _build_option_lookup(
    questionnaire: Mapping[str, Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Maps question IDs to lookup tables keyed by option ID and labels."""
    lookup: dict[str, dict[str, dict[str, Any]]] = {}
    prefix = "(Recommended) "
    for round_data in questionnaire.get("rounds", ()):
        for question in round_data.get("questions", ()):
            q_id = str(question["id"])
            option_map: dict[str, dict[str, Any]] = {}
            for option in question.get("options", ()):
                option_map[str(option["id"])] = option
                label = str(option["label"])
                option_map[label] = option
                if label.startswith(prefix):
                    option_map[label[len(prefix) :]] = option
            lookup[q_id] = option_map
    return lookup


def _deep_merge_mapping(
    base: dict[str, Any],
    patch: Mapping[str, Any],
) -> None:
    """Recursively merges ``patch`` into ``base`` in place."""
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_merge_mapping(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def _apply_dotted_override(
    target: dict[str, Any],
    dotted_key: str,
    value: Any,
) -> None:
    """Applies a dotted override path like ``evolution.target_score``."""
    parts = [part.strip() for part in dotted_key.split(".")]
    if not parts or any(not part for part in parts):
        raise exceptions.ConfigError(f"Invalid override key {dotted_key!r}.")
    cursor: dict[str, Any] = target
    for segment in parts[:-1]:
        if segment not in cursor or not isinstance(cursor[segment], dict):
            raise exceptions.ConfigError(
                f"Unknown config section {segment!r} in override "
                f"{dotted_key!r}."
            )
        cursor = cursor[segment]
    leaf = parts[-1]
    if leaf not in cursor:
        raise exceptions.ConfigError(f"Unknown config field {dotted_key!r}.")
    if isinstance(value, Mapping) and isinstance(cursor[leaf], dict):
        _deep_merge_mapping(cursor[leaf], value)
    else:
        cursor[leaf] = copy.deepcopy(value)


def _apply_selections_and_overrides(
    task_settings: dict[str, Any],
    option_lookup: Mapping[str, Mapping[str, dict[str, Any]]],
    selections: Mapping[str, str] | None,
    overrides: Mapping[str, Any] | None,
) -> dict[str, str]:
    """Applies questionnaire selections and overrides onto ``task_settings``."""
    applied: dict[str, str] = {}
    if selections:
        ordered_keys = [key for key in _QUESTION_ORDER if key in selections] + [
            key for key in selections if key not in _QUESTION_ORDER
        ]
        for question_id in ordered_keys:
            if question_id not in option_lookup:
                raise exceptions.ConfigError(
                    f"Unknown questionnaire question {question_id!r}."
                )
            chosen = str(selections[question_id])
            option = option_lookup[question_id].get(chosen)
            if option is None:
                raise exceptions.ConfigError(
                    f"Unknown option {chosen!r} for question {question_id!r}."
                )
            _deep_merge_mapping(task_settings, option["config_patch"])
            applied[question_id] = str(option["id"])
            if question_id == "schema_and_isolation":
                llm_patch = option["config_patch"].get("llm", {})
                for member in task_settings.get("llm_ensemble", ()):
                    if isinstance(member, dict):
                        member.update(llm_patch)
    if overrides:
        for key, value in overrides.items():
            _apply_dotted_override(task_settings, str(key), value)
    return applied


def _validate_questionnaire_args(
    round_number: int | None,
    seed_runtime_seconds: float | None,
) -> str | None:
    """Validates optional arguments for ``get_launch_questionnaire``."""
    if round_number is not None and round_number not in (1, 2, 3):
        return f"round_number must be 1, 2, 3, or None: {round_number=}"
    if seed_runtime_seconds is not None and (
        not math.isfinite(seed_runtime_seconds) or seed_runtime_seconds < 0.0
    ):
        return (
            "seed_runtime_seconds must be finite and non-negative: "
            f"{seed_runtime_seconds=}"
        )
    return None


def _load_serializable_task_settings(
    task_path: pathlib.Path,
    resolved_dir: pathlib.Path,
    config_path: pathlib.Path,
) -> dict[str, Any]:
    """Loads task config as a YAML-ready mapping preserving relative paths."""
    loaded = config.load_task_config(task_path)
    raw_yaml = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw_map = raw_yaml if isinstance(raw_yaml, Mapping) else {}
    task_settings = loaded.to_dict()
    task_settings.pop("task_dir", None)
    task_settings["seed_program_path"] = _relative_or_original_path(
        raw_map.get("seed_program_path"),
        loaded.seed_program_path,
        resolved_dir,
    )
    raw_eval = raw_map.get("evaluator")
    raw_eval_path = (
        raw_eval.get("evaluator_path")
        if isinstance(raw_eval, Mapping)
        else None
    )
    task_settings["evaluator"]["evaluator_path"] = _relative_or_original_path(
        raw_eval_path,
        loaded.evaluator.evaluator_path,
        resolved_dir,
    )
    return task_settings


def _build_effective_summary(
    validated: config.TaskConfig,
    task_dir: pathlib.Path,
) -> dict[str, Any]:
    """Builds a compact human- and agent-readable launch summary."""
    ensemble_members = [
        {
            "name": member.name or member.backend,
            "backend": member.backend,
            "model": member.model,
            "effort": member.effort,
            "timeout_seconds": member.timeout_seconds,
            "tier": member.tier,
            "weight": member.weight,
            "cost_weight": member.cost_weight,
        }
        for member in validated.llm_ensemble
    ]
    return {
        "task_name": validated.name,
        "task_dir": str(task_dir),
        "backend": validated.llm.backend,
        "model": validated.llm.model,
        "effort": validated.llm.effort,
        "timeout_seconds": validated.llm.timeout_seconds,
        "isolate_harness": validated.llm.isolate_harness,
        "use_json_schema": validated.llm.use_json_schema,
        "ensemble_size": len(ensemble_members),
        "llm_ensemble": ensemble_members,
        "ensemble_strategy": validated.evolution.ensemble_strategy,
        "max_iterations": validated.evolution.max_iterations,
        "max_wall_time_seconds": validated.evolution.max_wall_time_seconds,
        "target_score": validated.evolution.target_score,
        "max_stagnant_iterations": validated.evolution.max_stagnant_iterations,
        "num_islands": validated.archive.num_islands,
        "selection_strategy": validated.archive.selection_strategy,
        "puct_c": validated.archive.puct_c,
        "prompt_style": validated.evolution.prompt_style,
        "research_ideas": list(validated.research_ideas),
        "max_workers": validated.evolution.max_workers,
    }


def _resolve_target_backends(
    selected_backends: Sequence[str] | None,
    available_cli: Sequence[str],
) -> list[str]:
    """Determines target backends for Round 2 live model discovery."""
    if selected_backends:
        cleaned = [
            backend.strip().lower()
            for backend in selected_backends
            if isinstance(backend, str) and backend.strip()
        ]
        if cleaned:
            return cleaned
    return list(available_cli) if available_cli else ["openai"]


def _build_selected_rounds(
    *,
    available_cli: Sequence[str],
    target_backends: Sequence[str],
    seed_runtime_seconds: float | None,
    round_number: int | None,
    api_base: str | None,
) -> list[dict[str, Any]]:
    """Constructs the requested subset of the 3 launch questionnaire rounds."""
    if round_number == 1:
        return [_build_round_one(available_cli)]
    if round_number == 2:
        discovered = _discover_for_backends(target_backends, api_base=api_base)
        return [_build_round_two_model_effort(target_backends, discovered)]
    if round_number == 3:
        return [_build_round_three(seed_runtime_seconds)]
    discovered = _discover_for_backends(target_backends, api_base=api_base)
    return [
        _build_round_one(available_cli),
        _build_round_two_model_effort(target_backends, discovered),
        _build_round_three(seed_runtime_seconds),
    ]


def get_launch_questionnaire(
    task_dir: str,
    seed_runtime_seconds: float | None = None,
    round_number: int | None = None,
    selected_backends: Sequence[str] | None = None,
    api_base: str | None = None,
) -> dict[str, Any]:
    """Builds the 3-round dynamic harness-agnostic pre-launch menu.

    Round 1 covers saved profiles, backend/ensemble mode, and routing. Round 2
    dynamically populates live vendor models and supported reasoning efforts via
    :func:`discovery.discover_models`. Round 3 covers AlphaEvolve/ERA budgets,
    search presets, and early-stop guardrails.

    Args:
      task_dir: Path to a task directory containing ``config.yaml`` or directly
        to a task YAML configuration file.
      seed_runtime_seconds: Optional measured seed evaluation runtime in
        seconds; when above 5.0 seconds, adapts the recommended iteration and
        wall-time budget automatically.
      round_number: Optional filter (``1``, ``2``, or ``3``) to return only one
        round.
      selected_backends: Optional list of backend names selected in Round 1 to
        scope Round 2 live model & effort discovery.
      api_base: Optional OpenAI-compatible API base URL for Round 2 discovery.

    Returns:
      Dictionary containing ``ok``, detected environment metadata, ``rounds``,
      and ``harness_rendering_hints``.
    """
    arg_error = _validate_questionnaire_args(round_number, seed_runtime_seconds)
    if arg_error is not None:
        return _sanitize_payload({"ok": False, "error": arg_error})
    task_path = pathlib.Path(task_dir).expanduser()
    try:
        task_config = config.load_task_config(task_path)
    except exceptions.LocalAlphaEvolveError as error:
        return _sanitize_payload({"ok": False, "error": str(error)})

    resolved_dir, _ = _resolve_config_yaml_path(task_path)
    available_cli = list(list_backends()["available_cli_backends"])
    target_backends = _resolve_target_backends(selected_backends, available_cli)
    selected_rounds = _build_selected_rounds(
        available_cli=available_cli,
        target_backends=target_backends,
        seed_runtime_seconds=seed_runtime_seconds,
        round_number=round_number,
        api_base=api_base,
    )
    return _sanitize_payload(
        {
            "ok": True,
            "task_dir": str(resolved_dir),
            "task_name": task_config.name,
            "detected_outer_harness": _detect_outer_harness(),
            "available_cli_backends": available_cli,
            "target_backends": target_backends,
            "seed_runtime_seconds": seed_runtime_seconds,
            "rounds": selected_rounds,
            "harness_rendering_hints": copy.deepcopy(_HARNESS_RENDERING_HINTS),
        }
    )


def _apply_direct_era_settings(
    task_settings: dict[str, Any],
    *,
    research_ideas: Sequence[str] | None,
    selection_strategy: str | None,
    prompt_style: str | None,
) -> None:
    """Applies direct ERA keyword overrides onto serialized task settings."""
    if selection_strategy is not None:
        task_settings["archive"]["selection_strategy"] = selection_strategy
    if prompt_style is not None:
        task_settings["evolution"]["prompt_style"] = prompt_style
    if research_ideas is not None:
        task_settings["research_ideas"] = [
            str(idea).strip() for idea in research_ideas if str(idea).strip()
        ]


def _extract_profile_name(
    profile: str | None,
    selections: Mapping[str, str] | None,
) -> str | None:
    """Resolves a saved profile name from explicit kwarg or Round 1 choice."""
    if profile is not None and profile.strip():
        return profile.strip()
    if selections and "saved_profile" in selections:
        raw = str(selections["saved_profile"]).strip()
        if raw.startswith("profile:"):
            return raw.removeprefix("profile:").strip()
        prefix = "Saved profile: "
        if raw.startswith(prefix):
            return raw.removeprefix(prefix).strip()
    return None


def _apply_saved_profile_to_settings(
    settings: dict[str, Any],
    resolved_dir: pathlib.Path,
    profile_name: str,
) -> None:
    """Overlays a saved profile onto serialized task settings."""
    base_cfg = config.TaskConfig.from_dict(
        {**settings, "task_dir": str(resolved_dir)}
    )
    overlaid = profiles.apply_profile_to_config(base_cfg, profile_name)
    overlaid_settings = overlaid.to_dict()
    for section in ("llm", "llm_ensemble", "evolution", "archive"):
        settings[section] = copy.deepcopy(overlaid_settings[section])


def _has_explicit_timeout_override(
    overrides: Mapping[str, Any] | None,
) -> bool:
    """Returns True if ``overrides`` sets ``llm.timeout_seconds``."""
    if not overrides:
        return False
    if "llm.timeout_seconds" in overrides:
        return True
    raw_llm = overrides.get("llm")
    return isinstance(raw_llm, Mapping) and "timeout_seconds" in raw_llm


def _extract_agy_variant_map(
    questionnaire: Mapping[str, Any],
) -> dict[str, dict[str, str]]:
    """Collects ``model_id -> effort_variants`` maps from Round 2 options."""
    variants: dict[str, dict[str, str]] = {}
    for round_data in questionnaire.get("rounds", ()):
        for question in round_data.get("questions", ()):
            for option in question.get("options", ()):
                raw_variants = option.get("effort_variants")
                llm_patch = option.get("config_patch", {}).get("llm", {})
                model_id = llm_patch.get("model")
                if isinstance(raw_variants, Mapping) and model_id:
                    variants[str(model_id)] = {
                        str(k): str(v) for k, v in raw_variants.items()
                    }
    return variants


def _finalize_llm_arm_effort_and_timeout(
    arm: dict[str, Any],
    *,
    agy_variants: Mapping[str, Mapping[str, str]],
    explicit_timeout: bool,
    scale_timeout: bool,
) -> None:
    """Resolves ``agy`` effort-variant models and auto-scales timeouts."""
    backend = str(arm.get("backend", "")).strip().lower()
    raw_effort = arm.get("effort")
    normalized_effort = _normalize_effort_input(
        str(raw_effort) if raw_effort is not None else None
    )
    arm["effort"] = normalized_effort
    model_id = arm.get("model")
    effective_effort = normalized_effort

    if backend == "agy" and isinstance(model_id, str) and model_id.strip():
        if discovery.model_id_encodes_effort(model_id):
            arm["effort"] = None
            suffix = model_id.rsplit("-", 1)[-1].lower()
            effective_effort = effective_effort or suffix
        elif normalized_effort is not None:
            variant_map = agy_variants.get(model_id)
            if variant_map and normalized_effort in variant_map:
                arm["model"] = variant_map[normalized_effort]
                arm["effort"] = None

    if scale_timeout and not explicit_timeout and effective_effort is not None:
        arm["timeout_seconds"] = discovery.recommended_timeout_for_effort(
            effective_effort
        )


def _apply_effort_scaling_and_variants(
    settings: dict[str, Any],
    *,
    questionnaire: Mapping[str, Any],
    overrides: Mapping[str, Any] | None,
    effort_changed: bool,
) -> None:
    """Applies ``agy`` variant resolution and effort-scaled timeouts."""
    agy_variants = _extract_agy_variant_map(questionnaire)
    explicit_timeout = _has_explicit_timeout_override(overrides)
    llm_cfg = settings.get("llm")
    if isinstance(llm_cfg, dict):
        _finalize_llm_arm_effort_and_timeout(
            llm_cfg,
            agy_variants=agy_variants,
            explicit_timeout=explicit_timeout,
            scale_timeout=effort_changed or llm_cfg.get("effort") is not None,
        )
    explicit_ens = bool(overrides and "llm_ensemble" in overrides)
    for member in settings.get("llm_ensemble", ()):
        if isinstance(member, dict):
            _finalize_llm_arm_effort_and_timeout(
                member,
                agy_variants=agy_variants,
                explicit_timeout=explicit_ens,
                scale_timeout=True,
            )


def _build_profile_from_config(validated: config.TaskConfig) -> dict[str, Any]:
    """Extracts a reusable profile payload from a validated ``TaskConfig``."""
    payload: dict[str, Any] = {
        "llm": validated.llm.to_dict(),
        "evolution": {
            "ensemble_strategy": validated.evolution.ensemble_strategy,
            "prompt_style": validated.evolution.prompt_style,
            "max_workers": validated.evolution.max_workers,
        },
        "archive": {
            "selection_strategy": validated.archive.selection_strategy,
            "puct_c": validated.archive.puct_c,
            "puct_backprop_on_failure": (
                validated.archive.puct_backprop_on_failure
            ),
        },
    }
    if validated.llm_ensemble:
        payload["llm_ensemble"] = [
            member.to_dict() for member in validated.llm_ensemble
        ]
    return payload


def _validate_and_persist_task_config(
    task_settings: Mapping[str, Any],
    resolved_dir: pathlib.Path,
    config_path: pathlib.Path,
    *,
    dry_run: bool,
) -> config.TaskConfig:
    """Validates task settings and atomically writes ``config.yaml``."""
    validated = config.TaskConfig.from_dict(
        {**task_settings, "task_dir": str(resolved_dir)}
    )
    if dry_run:
        return validated
    _atomic_write_text(
        config_path, yaml.safe_dump(dict(task_settings), sort_keys=False)
    )
    return config.load_task_config(config_path)


def _build_configure_response(
    resolved_dir: pathlib.Path,
    config_path: pathlib.Path,
    validated: config.TaskConfig,
    applied: Mapping[str, str],
    *,
    dry_run: bool,
    profile_applied: str | None = None,
    saved_profile: str | None = None,
) -> dict[str, Any]:
    """Builds the standardized response dictionary for ``configure_task``."""
    return _sanitize_payload(
        {
            "ok": True,
            "task_dir": str(resolved_dir),
            "config_path": str(config_path),
            "dry_run": dry_run,
            "profile_applied": profile_applied,
            "saved_profile": saved_profile,
            "applied_selections": dict(applied),
            "effective_summary": _build_effective_summary(
                validated, resolved_dir
            ),
            "cli_command": f"algo-evolve run --task {resolved_dir}",
        }
    )


def _load_configure_questionnaire(
    task_dir: str,
    *,
    selections: Mapping[str, str] | None,
    selected_backends: Sequence[str] | None,
    api_base: str | None,
) -> dict[str, Any]:
    """Loads the questionnaire rounds needed to resolve ``configure_task``."""
    round2_keys = {"model_selection", "effort_level", "ensemble_model_mapping"}
    needs_r2 = bool(
        selected_backends
        or api_base
        or (selections and any(key in round2_keys for key in selections))
    )
    if needs_r2:
        return get_launch_questionnaire(
            task_dir,
            selected_backends=selected_backends,
            api_base=api_base,
        )
    r1 = get_launch_questionnaire(task_dir, round_number=1)
    if not r1.get("ok"):
        return r1
    r3 = get_launch_questionnaire(task_dir, round_number=3)
    if not r3.get("ok"):
        return r3
    return {**r1, "rounds": [*r1["rounds"], *r3["rounds"]]}


def _apply_configure_pipeline(
    *,
    task_path: pathlib.Path,
    resolved_dir: pathlib.Path,
    config_path: pathlib.Path,
    questionnaire: Mapping[str, Any],
    selections: Mapping[str, str] | None,
    overrides: Mapping[str, Any] | None,
    research_ideas: Sequence[str] | None,
    selection_strategy: str | None,
    prompt_style: str | None,
    profile_name: str | None,
    save_as_profile: str | None,
    dry_run: bool,
) -> tuple[config.TaskConfig, dict[str, str], str | None]:
    """Runs the full validation, overlay, and persistence pipeline."""
    settings = _load_serializable_task_settings(
        task_path, resolved_dir, config_path
    )
    prior_effort = settings.get("llm", {}).get("effort")
    if profile_name is not None:
        _apply_saved_profile_to_settings(settings, resolved_dir, profile_name)
    applied = _apply_selections_and_overrides(
        settings, _build_option_lookup(questionnaire), selections, overrides
    )
    _apply_direct_era_settings(
        settings,
        research_ideas=research_ideas,
        selection_strategy=selection_strategy,
        prompt_style=prompt_style,
    )
    _apply_effort_scaling_and_variants(
        settings,
        questionnaire=questionnaire,
        overrides=overrides,
        effort_changed=settings.get("llm", {}).get("effort") != prior_effort,
    )
    validated = _validate_and_persist_task_config(
        settings, resolved_dir, config_path, dry_run=dry_run
    )
    saved_name: str | None = None
    if save_as_profile and save_as_profile.strip() and not dry_run:
        saved_name = save_as_profile.strip()
        profiles.save_profile(saved_name, _build_profile_from_config(validated))
    return (validated, applied, saved_name)


def configure_task(
    task_dir: str,
    selections: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
    dry_run: bool = False,
    research_ideas: Sequence[str] | None = None,
    selection_strategy: str | None = None,
    prompt_style: str | None = None,
    profile: str | None = None,
    save_as_profile: str | None = None,
    selected_backends: Sequence[str] | None = None,
    api_base: str | None = None,
) -> dict[str, Any]:
    """Applies profile, 3-round selections, and overrides to a task config.

    Automatically scales ``timeout_seconds`` based on explicit reasoning effort
    (unless explicitly overridden), resolves ``agy`` effort-variant model IDs
    without conflicting ``--effort`` flags, validates via
    :meth:`config.TaskConfig.from_dict`, optionally saves a reusable profile,
    and atomically writes ``config.yaml`` unless ``dry_run=True``.

    Args:
      task_dir: Path to a task directory or task YAML configuration file.
      selections: Optional mapping of questionnaire question IDs to chosen
        option IDs or exact option labels.
      overrides: Optional mapping of dotted keys (such as ``llm.model`` or
        ``evolution.target_score``) or nested dicts to merge after selections.
      dry_run: If True, validates and returns the effective configuration
        without writing ``config.yaml`` to disk.
      research_ideas: Optional ERA research hypotheses to save in config.
      selection_strategy: Optional archive selection strategy override.
      prompt_style: Optional evolution prompt style override.
      profile: Optional saved profile name to overlay before selections.
      save_as_profile: Optional profile name to persist the final settings.
      selected_backends: Optional Round 1 backends for Round 2 option lookup.
      api_base: Optional OpenAI-compatible API base URL for Round 2 lookup.

    Returns:
      Dictionary with ``ok``, ``task_dir``, ``config_path``, ``dry_run``,
      ``profile_applied``, ``saved_profile``, ``applied_selections``,
      ``effective_summary``, and ``cli_command``.
    """
    questionnaire = _load_configure_questionnaire(
        task_dir,
        selections=selections,
        selected_backends=selected_backends,
        api_base=api_base,
    )
    if not questionnaire.get("ok"):
        return questionnaire

    task_path = pathlib.Path(task_dir).expanduser()
    resolved_dir, config_path = _resolve_config_yaml_path(task_path)
    profile_name = _extract_profile_name(profile, selections)
    try:
        validated, applied, saved_name = _apply_configure_pipeline(
            task_path=task_path,
            resolved_dir=resolved_dir,
            config_path=config_path,
            questionnaire=questionnaire,
            selections=selections,
            overrides=overrides,
            research_ideas=research_ideas,
            selection_strategy=selection_strategy,
            prompt_style=prompt_style,
            profile_name=profile_name,
            save_as_profile=save_as_profile,
            dry_run=dry_run,
        )
    except (exceptions.LocalAlphaEvolveError, ValueError, OSError) as error:
        return _sanitize_payload({"ok": False, "error": str(error)})
    return _build_configure_response(
        resolved_dir,
        config_path,
        validated,
        applied,
        dry_run=dry_run,
        profile_applied=profile_name,
        saved_profile=saved_name,
    )


TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "ping": ping,
    "list_backends": list_backends,
    "list_models": list_models,
    "manage_profiles": manage_profiles,
    "scaffold_task": scaffold_task,
    "validate_task": validate_task,
    "get_launch_questionnaire": get_launch_questionnaire,
    "configure_task": configure_task,
    "run_evolution": run_evolution,
    "resume_evolution": resume_evolution,
    "inspect_run": inspect_run,
    "get_best_program": get_best_program,
}


def register_tools(server_app: Any) -> Any:
    """Registers all local-alphaevolve MCP tool handlers on a server object.

    Args:
      server_app: An MCP server instance exposing a ``.tool()`` decorator
        (such as ``mcp.server.MCPServer`` or ``mcp.server.fastmcp.FastMCP``).

    Returns:
      The same ``server_app`` instance after registering every handler in
      :data:`TOOLS`.
    """
    for tool_fn in TOOLS.values():
        server_app.tool()(tool_fn)
    return server_app


def _create_mcp_app() -> Any:
    """Instantiates the MCP server using mcp 2.x or mcp 1.x FastMCP."""
    for module_name, attr_name in (
        ("mcp.server", "MCPServer"),
        ("mcp.server.fastmcp", "FastMCP"),
    ):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        server_cls = getattr(module, attr_name, None)
        if server_cls is not None:
            return register_tools(server_cls("algo-evolve"))
    raise exceptions.LocalAlphaEvolveError(
        "The optional `mcp` package is not installed. Install with "
        "`uv sync --extra mcp` (or `uv pip install mcp`), or use CLI mode: "
        "`algo-evolve-mcp call <tool> '<json-args>'`."
    )


def run_mcp_server() -> None:
    """Starts the local-alphaevolve MCP stdio server.

    Raises:
      exceptions.LocalAlphaEvolveError: If the optional ``mcp`` package is not
        installed in the active Python environment.
    """
    app = _create_mcp_app()
    app.run()


def _usage_text() -> str:
    """Builds concise CLI usage text listing all supported MCP tools."""
    tool_lines = "\n".join(f"  {tool_name}" for tool_name in TOOLS)
    return (
        "usage: algo-evolve-mcp                      "
        "(MCP stdio server)\n"
        "       algo-evolve-mcp list                 "
        "(list tool names)\n"
        "       algo-evolve-mcp call <tool> '<json>' "
        "(invoke one tool)\n\n"
        f"tools:\n{tool_lines}"
    )


def run_cli(argv: Sequence[str]) -> int:
    """Executes one MCP tool handler in CLI JSON mode.

    Args:
      argv: Command-line arguments after the executable name.

    Returns:
      Process exit code (``0`` on success, ``1`` on tool or argument failure).
    """
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage_text())
        return 0
    if argv[0] == "list":
        print(json.dumps({"ok": True, "tools": list(TOOLS)}, indent=2))
        return 0
    if argv[0] != "call":
        print(_usage_text(), file=sys.stderr)
        return 1
    if len(argv) < 2 or argv[1] not in TOOLS:
        unknown = argv[1] if len(argv) >= 2 else "(none)"
        available = ", ".join(TOOLS)
        print(
            f"Unknown tool {unknown!r}; expected one of: {available}",
            file=sys.stderr,
        )
        return 1

    raw_args = argv[2] if len(argv) >= 3 else "{}"
    try:
        parsed_kwargs = json.loads(raw_args)
    except json.JSONDecodeError as error:
        print(f"Invalid JSON arguments: {error}", file=sys.stderr)
        return 1
    if not isinstance(parsed_kwargs, dict):
        print("Tool arguments must decode to a JSON object.", file=sys.stderr)
        return 1

    try:
        result = TOOLS[argv[1]](**parsed_kwargs)
    except TypeError as error:
        print(f"Invalid arguments for {argv[1]}: {error}", file=sys.stderr)
        return 1

    print(json.dumps(_sanitize_payload(result), indent=2, allow_nan=False))
    return 0 if result.get("ok") is not False else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``local-alphaevolve-mcp`` console script.

    Invokes the stdio MCP server when called with no arguments, or dispatches
    a single tool call in CLI JSON mode when arguments are supplied.

    Args:
      argv: Optional argument list. Uses ``sys.argv[1:]`` when omitted.

    Returns:
      Process exit code (``0`` on success, ``1`` on failure).
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        return run_cli(args)
    try:
        run_mcp_server()
    except exceptions.LocalAlphaEvolveError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
