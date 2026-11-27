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

"""MCP server and CLI JSON bridge for local-alphaevolve.

Exposes the core evolutionary workflow over two identical interfaces:

  local-alphaevolve-mcp                      # MCP stdio server (needs ``mcp``)
  local-alphaevolve-mcp call <tool> '<json>' # CLI JSON mode (no ``mcp`` needed)

All tool handlers are plain module-level functions returning JSON-serializable
dictionaries so coding agents and tests can invoke them directly.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import importlib
import json
import math
import os
import pathlib
import shutil
import sys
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
_DIAGNOSTICS_EXCERPT_CHARS = 400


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


def _apply_evolution_overrides(
    task_config: config.TaskConfig,
    *,
    workers: int | None = None,
    seed: int | None = None,
    iterations: int | None = None,
    is_resume: bool = False,
) -> None:
    """Applies optional search loop overrides onto ``task_config``."""
    if workers is not None:
        if workers < 1:
            raise exceptions.ConfigError(
                f"workers must be at least 1: {workers=}"
            )
        task_config.evolution.max_workers = workers
    if seed is not None and not is_resume:
        task_config.evolution.seed = seed
    if iterations is not None and not is_resume:
        if iterations < 0:
            raise exceptions.ConfigError(
                f"iterations must be non-negative: {iterations=}"
            )
        task_config.evolution.max_iterations = iterations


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
) -> str:
    """Builds the YAML configuration text for a scaffolded task."""
    llm_settings: dict[str, Any] = {"backend": backend}
    if model is not None:
        llm_settings["model"] = model
    if effort is not None:
        llm_settings["effort"] = effort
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
        "evolution": {
            "max_iterations": int(max_iterations),
            "max_workers": int(max_workers),
            "evolve_entire_file": bool(evolve_entire_file),
        },
    }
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
            "server": "local-alphaevolve",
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
            is_resume=False,
        )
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

    completed = (
        max(0, int(checkpoint.get("next_iteration", 1)) - 1)
        if checkpoint is not None
        else (max(record.iteration for record in traces) if traces else 0)
    )
    stats = dict(checkpoint.get("stats", {})) if checkpoint is not None else {}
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
            "completed_iterations": completed,
            "max_iterations": task_config.evolution.max_iterations,
            "best_program_path": str(best_path) if best_path.exists() else None,
            "stats": stats,
            "recent_errors": _extract_recent_errors(
                traces,
                limit=max(0, max_recent_errors),
            ),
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


TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "ping": ping,
    "list_backends": list_backends,
    "scaffold_task": scaffold_task,
    "validate_task": validate_task,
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
            return register_tools(server_cls("local-alphaevolve"))
    raise exceptions.LocalAlphaEvolveError(
        "The optional `mcp` package is not installed. Install with "
        "`uv sync --extra mcp` (or `uv pip install mcp`), or use CLI mode: "
        "`local-alphaevolve-mcp call <tool> '<json-args>'`."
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
        "usage: local-alphaevolve-mcp                      "
        "(MCP stdio server)\n"
        "       local-alphaevolve-mcp list                 "
        "(list tool names)\n"
        "       local-alphaevolve-mcp call <tool> '<json>' "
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
