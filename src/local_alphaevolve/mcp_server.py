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
from local_alphaevolve import storage

_CLI_BACKENDS = ("agy", "claude", "codex")
_ALL_BACKENDS = ("agy", "claude", "codex", "openai", "mock")
_VALID_EFFORTS = frozenset({"minimal", "low", "medium", "high", "xhigh", "max"})
_VALID_ENSEMBLE_STRATEGIES = frozenset(
    {"weighted", "ucb1", "discounted_ucb", "tiered"}
)
_VALID_SELECTION_STRATEGIES = frozenset({"softmax", "puct", "hybrid"})
_VALID_PROMPT_STYLES = frozenset({"alphaevolve", "era_plan_rewrite", "hybrid"})
_DIAGNOSTICS_EXCERPT_CHARS = 400
_SLOW_EVAL_THRESHOLD_SECONDS = 5.0
_QUESTION_ORDER: tuple[str, ...] = (
    "backend_mode",
    "routing_and_effort",
    "schema_and_isolation",
    "stopping_budget",
    "search_and_concurrency",
    "early_stop_guardrails",
)
_HARNESS_RENDERING_HINTS: dict[str, dict[str, str]] = {
    "antigravity": {
        "tool": "ask_question",
        "notes": (
            "Ask Round 1 then Round 2 (3 questions per round) with "
            "(Recommended) first; accept Other for custom overrides."
        ),
    },
    "claude": {
        "tool": "AskUserQuestion",
        "notes": (
            "Ask Round 1 then Round 2; map each question's options directly "
            "and pass custom text to configure_task overrides."
        ),
    },
    "codex": {
        "tool": "request_user_input",
        "notes": (
            "Ask Round 1 then Round 2 with (Recommended) first; forward "
            "custom answers to configure_task overrides."
        ),
    },
    "fallback": {
        "tool": "markdown_list",
        "notes": (
            "Render numbered multiple-choice options with (Recommended) first "
            "and accept custom key=value overrides."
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
        if effort not in _VALID_EFFORTS:
            raise exceptions.ConfigError(
                f"Unsupported effort {effort!r}; expected one of "
                f"{', '.join(sorted(_VALID_EFFORTS))}."
            )
        task_config.llm.effort = effort
        for member in task_config.llm_ensemble:
            member.effort = effort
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
    if effort is not None:
        llm_settings["effort"] = effort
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
      summary, top candidates, recent errors, and ``best_program.py`` path.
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


def _build_round_one(available_cli: Sequence[str]) -> dict[str, Any]:
    """Constructs Round 1 (Backend, Model/Effort & Routing) questionnaire."""
    return {
        "round": 1,
        "id": "backend_routing",
        "title": "Backend, Model/Effort & Routing",
        "questions": [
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


def _build_round_two(
    seed_runtime_seconds: float | None,
) -> dict[str, Any]:
    """Constructs Round 2 (Budget, Search & Guardrails) questionnaire."""
    return {
        "round": 2,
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
    if round_number is not None and round_number not in (1, 2):
        return f"round_number must be 1, 2, or None: {round_number=}"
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


def get_launch_questionnaire(
    task_dir: str,
    seed_runtime_seconds: float | None = None,
    round_number: int | None = None,
) -> dict[str, Any]:
    """Builds the 2-round harness-agnostic pre-launch configuration menu.

    Dynamically inspects installed CLI backends (``agy``, ``claude``,
    ``codex``) and the target task's configuration to return structured
    multiple-choice options with ``(Recommended)`` defaults and concrete
    ``config_patch`` payloads.

    Args:
      task_dir: Path to a task directory containing ``config.yaml`` or directly
        to a task YAML configuration file.
      seed_runtime_seconds: Optional measured seed evaluation runtime in
        seconds; when above 5.0 seconds, adapts the recommended iteration and
        wall-time budget automatically.
      round_number: Optional filter (``1`` or ``2``) to return only one round.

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
    all_rounds = [
        _build_round_one(available_cli),
        _build_round_two(seed_runtime_seconds),
    ]
    selected_rounds = (
        all_rounds if round_number is None else [all_rounds[round_number - 1]]
    )
    return _sanitize_payload(
        {
            "ok": True,
            "task_dir": str(resolved_dir),
            "task_name": task_config.name,
            "detected_outer_harness": _detect_outer_harness(),
            "available_cli_backends": available_cli,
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
) -> dict[str, Any]:
    """Builds the standardized response dictionary for ``configure_task``."""
    return _sanitize_payload(
        {
            "ok": True,
            "task_dir": str(resolved_dir),
            "config_path": str(config_path),
            "dry_run": dry_run,
            "applied_selections": dict(applied),
            "effective_summary": _build_effective_summary(
                validated, resolved_dir
            ),
            "cli_command": f"algo-evolve run --task {resolved_dir}",
        }
    )


def configure_task(
    task_dir: str,
    selections: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
    dry_run: bool = False,
    research_ideas: Sequence[str] | None = None,
    selection_strategy: str | None = None,
    prompt_style: str | None = None,
) -> dict[str, Any]:
    """Applies pre-launch questionnaire selections and overrides to a task.

    Validates the resulting config via :meth:`config.TaskConfig.from_dict`
    and atomically writes ``config.yaml`` (preserving relative task paths)
    unless ``dry_run=True``.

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

    Returns:
      Dictionary with ``ok``, ``task_dir``, ``config_path``, ``dry_run``,
      ``applied_selections``, ``effective_summary``, and ``cli_command``.
    """
    questionnaire = get_launch_questionnaire(task_dir)
    if not questionnaire.get("ok"):
        return questionnaire

    task_path = pathlib.Path(task_dir).expanduser()
    resolved_dir, config_path = _resolve_config_yaml_path(task_path)
    try:
        settings = _load_serializable_task_settings(
            task_path, resolved_dir, config_path
        )
        applied = _apply_selections_and_overrides(
            settings, _build_option_lookup(questionnaire), selections, overrides
        )
        _apply_direct_era_settings(
            settings,
            research_ideas=research_ideas,
            selection_strategy=selection_strategy,
            prompt_style=prompt_style,
        )
        validated = _validate_and_persist_task_config(
            settings, resolved_dir, config_path, dry_run=dry_run
        )
    except (exceptions.LocalAlphaEvolveError, ValueError, OSError) as error:
        return _sanitize_payload({"ok": False, "error": str(error)})
    return _build_configure_response(
        resolved_dir, config_path, validated, applied, dry_run=dry_run
    )


TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "ping": ping,
    "list_backends": list_backends,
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
