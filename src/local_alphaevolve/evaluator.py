# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 local-alphaevolve contributors.
# Inspired by Google DeepMind's alphaevolve (Copyright 2026 Google LLC,
# Apache License 2.0).

"""GPU-ready, problem-agnostic subprocess evaluator for candidate programs.

Executes task evaluators in isolated subprocesses with process-group timeout
enforcement, configurable Python interpreters, and per-worker environment
overrides (such as ``CUDA_VISIBLE_DEVICES``). Supports Python function-mode
evaluators, CLI evaluators, and DeepMind ``scores_to_maximize`` dict outputs.
"""

import ast
from collections.abc import Mapping
import json
import logging
import math
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

from local_alphaevolve import config
from local_alphaevolve import models

_LOGGER = logging.getLogger(__name__)
_RESULT_SENTINEL = "__LOCAL_ALPHAEVOLVE_EVAL_RESULT__"
_CLI_FALLBACK_SENTINEL = "__LOCAL_ALPHAEVOLVE_CLI_FALLBACK__"
_MAX_DIAGNOSTICS_CHARS = 4000
_VALID_MODES = frozenset({"auto", "function", "cli"})

_FUNCTION_HARNESS = """
import dataclasses
import importlib.util
import json
import math
import os
import sys

SENTINEL = "__LOCAL_ALPHAEVOLVE_EVAL_RESULT__"
FALLBACK = "__LOCAL_ALPHAEVOLVE_CLI_FALLBACK__"


def _sanitize(obj):
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return "nan"
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, (int, str)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return str(obj)


def _to_mapping(result):
    if isinstance(result, dict):
        return result
    to_dict = getattr(result, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    if dataclasses.is_dataclass(result):
        return dataclasses.asdict(result)
    if hasattr(result, "score") or hasattr(result, "passed"):
        return {
            "passed": getattr(result, "passed", True),
            "score": getattr(result, "score", float("-inf")),
            "metrics": getattr(result, "metrics", {}),
            "diagnostics": getattr(result, "diagnostics", ""),
            "error": getattr(result, "error", None),
            "features": getattr(result, "features", {}),
            "runtime_seconds": getattr(result, "runtime_seconds", 0.0),
        }
    raise TypeError(f"Unsupported evaluator return type: {type(result)!r}")


def _main():
    eval_path = os.path.abspath(sys.argv[1])
    candidate_path = os.path.abspath(sys.argv[2])
    mode = sys.argv[3]
    eval_dir = os.path.dirname(eval_path)
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)
    spec = importlib.util.spec_from_file_location(
        "lae_task_evaluator", eval_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load evaluator spec from {eval_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    evaluate_fn = getattr(module, "evaluate", None)
    if not callable(evaluate_fn):
        if mode == "auto":
            print(FALLBACK, flush=True)
            return
        raise AttributeError(
            f"Evaluator {eval_path} does not define callable evaluate()"
        )
    raw = evaluate_fn(candidate_path)
    payload = _sanitize(_to_mapping(raw))
    encoded = json.dumps(payload, allow_nan=False)
    print(f"\\n{SENTINEL}\\n{encoded}", flush=True)


_main()
"""


def _cap_diagnostics(text: str, max_chars: int = _MAX_DIAGNOSTICS_CHARS) -> str:
    """Caps diagnostic output to ``max_chars``, keeping the most recent tail."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    prefix = "... [truncated] ...\n"
    keep = max(max_chars - len(prefix), 0)
    return f"{prefix}{stripped[-keep:]}"


def _decode_stream(raw: str | bytes | None) -> str:
    """Decodes a subprocess stdout/stderr chunk to text safely."""
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return raw


def _combine_output(stdout: str, stderr: str) -> str:
    """Combines non-empty stdout and stderr sections for diagnostics."""
    parts: list[str] = []
    if stdout.strip():
        parts.append(f"stdout:\n{stdout.strip()}")
    if stderr.strip():
        parts.append(f"stderr:\n{stderr.strip()}")
    return "\n\n".join(parts)


def _parse_float(value: Any, default: float = float("-inf")) -> float:
    """Parses a numeric or string float value safely, handling non-finites."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"-inf", "-infinity"}:
            return float("-inf")
        if lowered in {"inf", "+inf", "infinity", "+infinity"}:
            return float("inf")
        if lowered == "nan":
            return float("nan")
        try:
            return float(lowered)
        except ValueError:
            return default
    return default


def _extract_trailing_json(stripped: str) -> tuple[dict[str, Any], str]:
    """Extracts the trailing JSON object from stripped CLI stdout."""
    lines = stripped.splitlines()
    last_line = lines[-1].strip()
    if last_line.startswith("{") and last_line.endswith("}"):
        try:
            parsed = json.loads(last_line)
            if isinstance(parsed, dict):
                return (parsed, "\n".join(lines[:-1]).strip())
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    search_pos = len(stripped)
    while True:
        brace_idx = stripped.rfind("{", 0, search_pos)
        if brace_idx < 0:
            break
        try:
            parsed, end_offset = decoder.raw_decode(stripped[brace_idx:])
            trailing = stripped[brace_idx + end_offset :].strip()
            if isinstance(parsed, dict) and not trailing:
                return (parsed, stripped[:brace_idx].strip())
        except json.JSONDecodeError:
            pass
        search_pos = brace_idx
    raise ValueError("No trailing JSON object found in evaluator stdout.")


def _extract_json_payload(stdout: str) -> tuple[dict[str, Any], str]:
    """Extracts the JSON evaluation dict and preceding log output from stdout.

    Args:
        stdout: Captured standard output from the evaluator subprocess.

    Returns:
        A tuple ``(payload, prefix_logs)`` containing the parsed JSON mapping
        and any non-JSON stdout printed before the payload.

    Raises:
        ValueError: If no valid JSON object can be parsed from stdout.
    """
    if _RESULT_SENTINEL in stdout:
        prefix, _, remainder = stdout.rpartition(_RESULT_SENTINEL)
        try:
            parsed = json.loads(remainder.strip())
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Failed to parse JSON after sentinel: {error}"
            ) from error
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Expected JSON object after sentinel, got {type(parsed)!r}"
            )
        return (parsed, prefix.strip())

    stripped = stdout.strip()
    if not stripped:
        raise ValueError("Evaluator produced empty stdout.")
    return _extract_trailing_json(stripped)


def _normalize_metrics(
    raw_metrics: Mapping[str, Any],
) -> dict[str, float | bool]:
    """Converts a raw metrics mapping into typed ``float | bool`` entries."""
    normalized: dict[str, float | bool] = {}
    for key, value in raw_metrics.items():
        if isinstance(value, bool):
            normalized[str(key)] = value
        elif isinstance(value, (int, float)):
            normalized[str(key)] = float(value)
        elif isinstance(value, str):
            parsed = _parse_float(value, default=float("nan"))
            if not math.isnan(parsed):
                normalized[str(key)] = parsed
    return normalized


def _normalize_features(raw_features: Mapping[str, Any]) -> dict[str, float]:
    """Converts a raw MAP-Elites features mapping into finite float entries."""
    normalized: dict[str, float] = {}
    for key, value in raw_features.items():
        if isinstance(value, bool):
            continue
        parsed = _parse_float(value, default=float("nan"))
        if math.isfinite(parsed):
            normalized[str(key)] = parsed
    return normalized


def _pick_primary_score(metrics: Mapping[str, float | bool]) -> float:
    """Selects a scalar primary score from DeepMind ``scores_to_maximize``."""
    for preferred in ("score", "combined_score"):
        if preferred in metrics and not isinstance(metrics[preferred], bool):
            return float(metrics[preferred])
    for value in metrics.values():
        if not isinstance(value, bool) and math.isfinite(float(value)):
            return float(value)
    return float("-inf")


def _normalize_deepmind_payload(
    payload: Mapping[str, Any],
    runtime_seconds: float,
    extra_logs: str,
) -> models.EvalResult:
    """Normalizes a DeepMind ``scores_to_maximize`` dictionary."""
    raw_scores = payload.get("scores_to_maximize")
    metrics = (
        _normalize_metrics(raw_scores)
        if isinstance(raw_scores, Mapping)
        else {}
    )
    score = _pick_primary_score(metrics)
    passed = (
        bool(payload["passed"]) if "passed" in payload else math.isfinite(score)
    )
    diagnostics_raw = payload.get("diagnostics")
    if diagnostics_raw is None and payload.get("output_artifacts") is not None:
        diagnostics_raw = str(payload["output_artifacts"])
    diagnostics = str(diagnostics_raw) if diagnostics_raw is not None else ""
    if not diagnostics and extra_logs:
        diagnostics = extra_logs
    features_raw = payload.get("features")
    features = (
        _normalize_features(features_raw)
        if isinstance(features_raw, Mapping)
        else {}
    )
    error_val = payload.get("error")
    error = str(error_val) if error_val is not None else None
    return models.EvalResult(
        passed=passed,
        score=score,
        metrics=metrics,
        diagnostics=_cap_diagnostics(diagnostics),
        error=error,
        features=features,
        runtime_seconds=runtime_seconds,
    )


def _normalize_eval_payload(
    payload: Mapping[str, Any],
    runtime_seconds: float,
    extra_logs: str,
) -> models.EvalResult:
    """Normalizes any supported evaluator JSON payload into ``EvalResult``."""
    if "scores_to_maximize" in payload:
        return _normalize_deepmind_payload(
            payload=payload,
            runtime_seconds=runtime_seconds,
            extra_logs=extra_logs,
        )

    score = _parse_float(payload.get("score"), default=float("-inf"))
    passed = (
        bool(payload["passed"]) if "passed" in payload else math.isfinite(score)
    )
    metrics_raw = payload.get("metrics")
    metrics = (
        _normalize_metrics(metrics_raw)
        if isinstance(metrics_raw, Mapping)
        else {}
    )
    features_raw = payload.get("features")
    features = (
        _normalize_features(features_raw)
        if isinstance(features_raw, Mapping)
        else {}
    )
    diagnostics_raw = payload.get("diagnostics")
    diagnostics = str(diagnostics_raw) if diagnostics_raw is not None else ""
    if not diagnostics and extra_logs:
        diagnostics = extra_logs
    error_val = payload.get("error")
    error = str(error_val) if error_val is not None else None
    return models.EvalResult(
        passed=passed,
        score=score,
        metrics=metrics,
        diagnostics=_cap_diagnostics(diagnostics),
        error=error,
        features=features,
        runtime_seconds=runtime_seconds,
    )


def _file_defines_evaluate(evaluator_path: pathlib.Path) -> bool:
    """Checks via AST whether ``evaluator_path`` defines ``evaluate``."""
    try:
        source = evaluator_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(evaluator_path))
    except (OSError, SyntaxError):
        return True
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "evaluate":
                return True
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "evaluate":
                    return True
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound_name = (
                    alias.asname if alias.asname is not None else alias.name
                )
                if bound_name == "evaluate":
                    return True
    return False


def _terminate_process_group(process: subprocess.Popen[str]) -> None:
    """Sends SIGTERM, then SIGKILL if needed, to a subprocess process group."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        process.wait(timeout=1.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        _LOGGER.warning(
            "Timed out waiting for killed process group %d",
            process.pid,
        )


def _run_subprocess(
    command: list[str],
    env: Mapping[str, str],
    cwd: pathlib.Path,
    timeout_seconds: float,
) -> tuple[int | None, str, str, bool]:
    """Runs a subprocess in its own session with strict process-group timeout.

    Args:
        command: Command and argument list to execute.
        env: Environment variables passed to the subprocess.
        cwd: Working directory for the subprocess.
        timeout_seconds: Maximum wall-clock runtime in seconds.

    Returns:
        A tuple ``(returncode, stdout, stderr, timed_out)``.
    """
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(env),
        cwd=str(cwd),
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
        return (process.returncode, stdout, stderr, False)
    except subprocess.TimeoutExpired as error:
        _terminate_process_group(process)
        partial_stdout = _decode_stream(error.stdout)
        partial_stderr = _decode_stream(error.stderr)
        try:
            tail_stdout, tail_stderr = process.communicate(timeout=1.0)
            partial_stdout = f"{partial_stdout}{tail_stdout}"
            partial_stderr = f"{partial_stderr}{tail_stderr}"
        except (subprocess.TimeoutExpired, ValueError, OSError):
            pass
        return (None, partial_stdout, partial_stderr, True)


def _failure_result(
    error_message: str,
    runtime_seconds: float,
    stdout: str = "",
    stderr: str = "",
) -> models.EvalResult:
    """Constructs a standardized failed ``EvalResult`` with capped logs."""
    combined = _combine_output(stdout, stderr)
    return models.EvalResult(
        passed=False,
        score=float("-inf"),
        diagnostics=_cap_diagnostics(combined),
        error=error_message,
        runtime_seconds=runtime_seconds,
    )


def _parse_success_output(
    stdout: str,
    stderr: str,
    runtime_seconds: float,
) -> models.EvalResult | None:
    """Parses stdout from a zero-exit evaluator subprocess."""
    if _CLI_FALLBACK_SENTINEL in stdout:
        return None
    try:
        payload, prefix_logs = _extract_json_payload(stdout)
    except ValueError as error:
        return _failure_result(
            f"Invalid evaluator JSON output: {error}",
            runtime_seconds=runtime_seconds,
            stdout=stdout,
            stderr=stderr,
        )
    return _normalize_eval_payload(
        payload=payload,
        runtime_seconds=runtime_seconds,
        extra_logs=_combine_output(prefix_logs, stderr),
    )


class SubprocessEvaluator:
    """Runs candidate program evaluations in isolated subprocesses.

    Supports custom Python interpreters, per-worker environment overrides
    (such as ``CUDA_VISIBLE_DEVICES``), both function-mode and CLI-mode task
    evaluators, DeepMind ``scores_to_maximize`` outputs, and strict
    process-group timeout termination.
    """

    def __init__(
        self,
        evaluator_config: config.EvaluatorConfig,
        task_dir: pathlib.Path,
    ) -> None:
        """Initializes the subprocess evaluator.

        Args:
            evaluator_config: Evaluator settings including script path, mode,
                Python binary, timeout, and environment overrides.
            task_dir: Root directory of the task used to resolve relative paths
                and set the subprocess working directory.
        """
        if evaluator_config.mode not in _VALID_MODES:
            raise ValueError(
                "evaluator_config.mode must be one of "
                f"{sorted(_VALID_MODES)}: {evaluator_config.mode=}"
            )
        if evaluator_config.timeout_seconds <= 0.0:
            raise ValueError(
                "evaluator_config.timeout_seconds must be positive: "
                f"{evaluator_config.timeout_seconds=}"
            )
        self._config = evaluator_config
        self._task_dir = task_dir.resolve()
        raw_path = pathlib.Path(evaluator_config.evaluator_path)
        if raw_path.is_absolute():
            self._evaluator_path = raw_path
        else:
            self._evaluator_path = (self._task_dir / raw_path).resolve()

    def evaluate(
        self,
        program_code: str,
        worker_index: int = 0,
    ) -> models.EvalResult:
        """Evaluates candidate Python source code in an isolated subprocess.

        Never raises on candidate runtime crashes, timeouts, or malformed JSON;
        all evaluation failures are returned as ``EvalResult(passed=False)``.

        Args:
            program_code: Full Python source code of the candidate program.
            worker_index: Zero-based worker slot index used to pick per-worker
                environment overrides from ``evaluator_config.worker_envs``.

        Returns:
            Normalized ``EvalResult`` including wall-clock runtime and capped
            diagnostics.
        """
        start_time = time.monotonic()
        if not self._evaluator_path.is_file():
            elapsed = time.monotonic() - start_time
            return models.EvalResult(
                passed=False,
                score=float("-inf"),
                error=f"Evaluator file not found: {self._evaluator_path}",
                runtime_seconds=elapsed,
            )

        python_bin = (
            self._config.python_bin
            if self._config.python_bin is not None
            else sys.executable
        )
        env = self._build_env(worker_index)
        with tempfile.TemporaryDirectory(prefix="lae_eval_") as temp_dir:
            candidate_path = pathlib.Path(temp_dir) / "candidate.py"
            candidate_path.write_text(program_code, encoding="utf-8")
            return self._execute_candidate(
                python_bin=python_bin,
                candidate_path=candidate_path,
                env=env,
                start_time=start_time,
            )

    def _build_env(self, worker_index: int) -> dict[str, str]:
        """Merges host, global evaluator, and per-worker environment dicts."""
        env = os.environ.copy()
        env.update(self._config.env)
        if self._config.worker_envs:
            slot = worker_index % len(self._config.worker_envs)
            env.update(self._config.worker_envs[slot])
        return env

    def _execute_candidate(
        self,
        python_bin: str,
        candidate_path: pathlib.Path,
        env: Mapping[str, str],
        start_time: float,
    ) -> models.EvalResult:
        """Dispatches subprocess execution according to configured mode."""
        mode = self._config.mode
        use_function = mode == "function" or (
            mode == "auto" and _file_defines_evaluate(self._evaluator_path)
        )
        if use_function:
            command = [
                python_bin,
                "-c",
                _FUNCTION_HARNESS,
                str(self._evaluator_path),
                str(candidate_path),
                mode,
            ]
            result = self._run_and_parse(command, env, start_time)
            if result is not None:
                return result

        cli_command = [
            python_bin,
            str(self._evaluator_path),
            str(candidate_path),
        ]
        cli_result = self._run_and_parse(cli_command, env, start_time)
        if cli_result is None:
            elapsed = time.monotonic() - start_time
            return models.EvalResult(
                passed=False,
                score=float("-inf"),
                error="Evaluator did not produce a result.",
                runtime_seconds=elapsed,
            )
        return cli_result

    def _run_and_parse(
        self,
        command: list[str],
        env: Mapping[str, str],
        start_time: float,
    ) -> models.EvalResult | None:
        """Executes a command and parses its output into ``EvalResult``."""
        try:
            returncode, stdout, stderr, timed_out = _run_subprocess(
                command=command,
                env=env,
                cwd=self._task_dir,
                timeout_seconds=self._config.timeout_seconds,
            )
        except OSError as error:
            return _failure_result(
                f"Failed to launch evaluator subprocess: {error}",
                runtime_seconds=time.monotonic() - start_time,
            )

        elapsed = time.monotonic() - start_time
        if timed_out:
            timeout = self._config.timeout_seconds
            return _failure_result(
                f"Evaluation timed out after {timeout:.1f}s",
                runtime_seconds=elapsed,
                stdout=stdout,
                stderr=stderr,
            )
        if returncode != 0:
            return _failure_result(
                f"Evaluator exited with status {returncode}",
                runtime_seconds=elapsed,
                stdout=stdout,
                stderr=stderr,
            )
        return _parse_success_output(stdout, stderr, elapsed)
