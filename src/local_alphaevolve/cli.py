# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 local-alphaevolve contributors.

"""Command-line interface for running and inspecting local-alphaevolve."""

import argparse
from collections.abc import Sequence
import json
import logging
import math
import pathlib
import re
import sys
import time
from typing import Any

from local_alphaevolve import archive
from local_alphaevolve import config
from local_alphaevolve import controller
from local_alphaevolve import exceptions
from local_alphaevolve import storage

_SUPPORTED_BACKENDS = ("agy", "claude", "codex", "openai", "mock")
_SUPPORTED_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
_SUPPORTED_ENSEMBLE_STRATEGIES = (
    "weighted",
    "ucb1",
    "discounted_ucb",
    "tiered",
)
_DURATION_PATTERN = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?|\.[0-9]+)\s*([a-zA-Z]*)\s*$"
)
_DURATION_MULTIPLIERS: dict[str, float] = {
    "": 1.0,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
}


def parse_duration_seconds(raw_duration: str) -> float:
    """Parses a positive wall-time duration string into seconds.

    Accepts plain numeric seconds (e.g. ``"45"``, ``"12.5"``) or suffixed
    values such as ``"30s"``, ``"5m"``, ``"1.5h"``, or ``"1d"``.

    Args:
        raw_duration: Human-readable positive duration string.

    Returns:
        Duration in seconds as a positive float.
    """
    match = _DURATION_PATTERN.match(raw_duration)
    if match is None:
        raise ValueError(f"Invalid duration format: {raw_duration!r}")
    amount = float(match.group(1))
    unit = match.group(2).lower()
    if unit not in _DURATION_MULTIPLIERS:
        raise ValueError(
            f"Unsupported duration unit {unit!r} in {raw_duration!r}"
        )
    seconds = amount * _DURATION_MULTIPLIERS[unit]
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(
            f"Duration must be finite and positive: {raw_duration!r}"
        )
    return seconds


def _configure_logging(verbose: bool) -> None:
    """Configures root logging for CLI execution."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _default_run_dir(task_name: str) -> pathlib.Path:
    """Builds a timestamped default output directory for a fresh run."""
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    safe_name = "".join(
        ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in task_name
    )
    return pathlib.Path("runs") / f"{safe_name}_{stamp}"


def _apply_cli_overrides(
    task_config: config.TaskConfig,
    args: argparse.Namespace,
    is_resume: bool,
) -> None:
    """Applies CLI flag overrides onto a loaded ``TaskConfig`` in place."""
    if args.unlimited and args.iterations is not None:
        raise exceptions.ConfigError(
            "--unlimited cannot be combined with --iterations."
        )
    if args.backend is not None:
        task_config.llm.backend = args.backend
        if task_config.llm_ensemble:
            task_config.llm_ensemble = []
    if args.model is not None:
        task_config.llm.model = args.model
        for member in task_config.llm_ensemble:
            member.model = args.model
    if args.effort is not None:
        task_config.llm.effort = args.effort
        for member in task_config.llm_ensemble:
            member.effort = args.effort
    if args.api_base is not None:
        task_config.llm.api_base = args.api_base
    if args.json_schema:
        task_config.llm.use_json_schema = True
    if args.workers is not None:
        task_config.evolution.max_workers = args.workers
    if args.seed is not None and not is_resume:
        task_config.evolution.seed = args.seed
    if args.unlimited:
        task_config.evolution.max_iterations = None
    elif args.iterations is not None and not is_resume:
        task_config.evolution.max_iterations = args.iterations
    if args.max_time is not None:
        try:
            task_config.evolution.max_wall_time_seconds = (
                parse_duration_seconds(args.max_time)
            )
        except ValueError as error:
            raise exceptions.ConfigError(str(error)) from error
    if args.target_score is not None:
        task_config.evolution.target_score = float(args.target_score)
    if args.max_stagnant is not None:
        if args.max_stagnant < 1:
            raise exceptions.ConfigError(
                f"--max-stagnant must be >= 1: {args.max_stagnant=}"
            )
        task_config.evolution.max_stagnant_iterations = args.max_stagnant
    if args.ensemble_strategy is not None:
        task_config.evolution.ensemble_strategy = args.ensemble_strategy


def _format_score(score: float) -> str:
    """Formats a score safely even when infinite or NaN."""
    if math.isfinite(score):
        return f"{score:.6f}"
    return str(score)


def _print_summary(summary: dict[str, Any]) -> None:
    """Prints a compact human-readable run summary to stdout."""
    print(f"Task: {summary['task_name']}")
    print(f"Run directory: {summary['run_dir']}")
    max_iters = summary.get("max_iterations")
    max_iters_label = str(max_iters) if max_iters is not None else "unlimited"
    print(f"Iterations: {summary['completed_iterations']}/{max_iters_label}")
    stop_reason = summary.get("stop_reason")
    print(f"Stop reason: {stop_reason if stop_reason is not None else 'none'}")
    print(f"Stagnant iterations: {summary.get('stagnant_iterations', 0)}")
    elapsed = float(summary.get("elapsed_wall_time_seconds", 0.0))
    print(f"Elapsed time: {elapsed:.2f}s")
    print(
        f"Archive size: {summary['archive_size']} "
        f"(Pareto front: {summary['pareto_front_size']})"
    )
    print(
        f"Best program: {summary['best_program_id']} "
        f"(score={_format_score(float(summary['best_score']))})"
    )
    metrics = summary.get("best_metrics") or {}
    if metrics:
        print(f"Best metrics: {json.dumps(metrics, sort_keys=True)}")
    stats = summary.get("stats") or {}
    if stats:
        stat_str = ", ".join(
            f"{key}={value}" for key, value in sorted(stats.items())
        )
        print(f"Stats: {stat_str}")
    best_path = summary.get("best_program_path")
    if best_path:
        print(f"Best program path: {best_path}")


def _build_parser() -> argparse.ArgumentParser:
    """Constructs the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="local-alphaevolve",
        description="CLI-first local evolutionary coding harness.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging output.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Run a fresh evolutionary search or resume from a checkpoint.",
    )
    source_group = run_parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--task",
        type=pathlib.Path,
        help="Path to a task directory or config.yaml file.",
    )
    source_group.add_argument(
        "--resume",
        type=pathlib.Path,
        help="Path to an existing run directory to resume from checkpoint.",
    )
    run_parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Output run directory (default: runs/<task>_<timestamp>).",
    )
    run_parser.add_argument(
        "--backend",
        choices=_SUPPORTED_BACKENDS,
        default=None,
        help="Override LLM backend.",
    )
    run_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override LLM model identifier.",
    )
    run_parser.add_argument(
        "--effort",
        choices=_SUPPORTED_EFFORTS,
        default=None,
        help="Override reasoning effort level (e.g. for agy).",
    )
    run_parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help="Override base URL for OpenAI-compatible HTTP backend.",
    )
    run_parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help=(
            "Target total evolution iterations (or extra iterations on "
            "--resume when <= completed)."
        ),
    )
    run_parser.add_argument(
        "--extra-iterations",
        type=int,
        default=None,
        help="Additional iterations to run beyond checkpoint on --resume.",
    )
    run_parser.add_argument(
        "--unlimited",
        action="store_true",
        help=(
            "Disable fixed iteration cap (stop via --max-time, --target-score, "
            "--max-stagnant, or Ctrl-C)."
        ),
    )
    run_parser.add_argument(
        "--max-time",
        type=str,
        default=None,
        help="Wall-clock budget (e.g. '45', '30s', '5m', '2h').",
    )
    run_parser.add_argument(
        "--target-score",
        type=float,
        default=None,
        help="Stop early once global best score reaches this threshold.",
    )
    run_parser.add_argument(
        "--max-stagnant",
        type=int,
        default=None,
        help="Stop early after N consecutive iterations without a new best.",
    )
    run_parser.add_argument(
        "--ensemble-strategy",
        choices=_SUPPORTED_ENSEMBLE_STRATEGIES,
        default=None,
        help="Override ensemble routing strategy.",
    )
    run_parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel evaluation/mutation workers.",
    )
    run_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for fresh runs.",
    )
    run_parser.add_argument(
        "--json-schema",
        action="store_true",
        help="Request JSON-schema structured mutation output from the backend.",
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect run statistics, best score, metrics, and artifact paths.",
    )
    inspect_parser.add_argument(
        "run_dir",
        type=pathlib.Path,
        help="Path to a local-alphaevolve run directory.",
    )
    return parser


def _handle_run(args: argparse.Namespace) -> int:
    """Executes the ``run`` subcommand."""
    if args.resume is not None:
        run_dir = args.resume
        run_storage = storage.RunStorage(run_dir)
        checkpoint = run_storage.load_checkpoint()
        if checkpoint is None:
            raise exceptions.ConfigError(
                f"No checkpoint.json found in {run_dir}"
            )
        task_config = run_storage.load_task_config()
        _apply_cli_overrides(task_config, args, is_resume=True)

        completed = max(0, int(checkpoint.get("next_iteration", 1)) - 1)
        additional_iterations: int | None = args.extra_iterations
        if additional_iterations is None and args.iterations is not None:
            if args.iterations > completed:
                task_config.evolution.max_iterations = args.iterations
            else:
                additional_iterations = args.iterations

        evo_controller = controller.EvolutionController.resume(
            run_dir=run_dir,
            additional_iterations=additional_iterations,
            task_config=task_config,
        )
        evo_controller.storage.save_task_config(evo_controller.task_config)
        evo_controller.run()
        _print_summary(evo_controller.get_summary())
        return 0

    task_config = config.load_task_config(args.task)
    _apply_cli_overrides(task_config, args, is_resume=False)
    run_dir = (
        args.output
        if args.output is not None
        else _default_run_dir(task_config.name)
    )
    evo_controller = controller.EvolutionController(
        task_config=task_config,
        run_dir=run_dir,
    )
    evo_controller.run(additional_iterations=args.extra_iterations)
    _print_summary(evo_controller.get_summary())
    return 0


def _handle_inspect(run_dir: pathlib.Path) -> int:
    """Executes the ``inspect`` subcommand for a completed or active run."""
    if not run_dir.exists():
        raise exceptions.ConfigError(f"Run directory does not exist: {run_dir}")
    run_storage = storage.RunStorage(run_dir)
    task_config = run_storage.load_task_config()
    checkpoint = run_storage.load_checkpoint()
    traces = run_storage.read_traces()

    best_id: str | None = None
    best_score = float("-inf")
    best_metrics: dict[str, Any] = {}
    archive_size = 0
    pareto_size = 0
    completed = 0
    stats: dict[str, Any] = {}
    stagnant_iterations = 0
    elapsed_wall_time_seconds = 0.0
    stop_reason: str | None = None

    if checkpoint is not None:
        completed = max(0, int(checkpoint.get("next_iteration", 1)) - 1)
        stats = dict(checkpoint.get("stats", {}))
        stagnant_iterations = int(checkpoint.get("stagnant_iterations", 0))
        elapsed_wall_time_seconds = float(
            checkpoint.get("elapsed_wall_time_seconds", 0.0)
        )
        raw_stop_reason = checkpoint.get("stop_reason")
        stop_reason = (
            str(raw_stop_reason) if raw_stop_reason is not None else None
        )
        archive_state = checkpoint.get("archive_state")
        if isinstance(archive_state, dict):
            restored_archive = archive.ProgramArchive.from_state(
                archive_state,
                task_config.archive,
            )
            archive_size = restored_archive.size
            pareto_size = len(restored_archive.get_pareto_front())
            best = restored_archive.get_best()
            if best is not None:
                best_id = best.program_id
                best_score = best.eval_result.score
                best_metrics = dict(best.eval_result.metrics)
    elif traces:
        completed = max(record.iteration for record in traces)
        for record in traces:
            if (
                record.eval_result is not None
                and record.eval_result.passed
                and record.eval_result.score > best_score
            ):
                best_id = record.candidate_id
                best_score = record.eval_result.score
                best_metrics = dict(record.eval_result.metrics)

    best_path = run_dir / "best_program.py"
    summary: dict[str, Any] = {
        "task_name": task_config.name,
        "run_dir": str(run_dir),
        "completed_iterations": completed,
        "max_iterations": task_config.evolution.max_iterations,
        "stagnant_iterations": stagnant_iterations,
        "elapsed_wall_time_seconds": elapsed_wall_time_seconds,
        "stop_reason": stop_reason,
        "archive_size": archive_size,
        "pareto_front_size": pareto_size,
        "best_program_id": best_id,
        "best_score": best_score,
        "best_metrics": best_metrics,
        "best_program_path": str(best_path) if best_path.exists() else None,
        "stats": stats,
    }
    _print_summary(summary)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``local-alphaevolve`` CLI.

    Args:
        argv: Optional sequence of command-line arguments. Uses ``sys.argv[1:]``
            when omitted.

    Returns:
        Process exit code (``0`` on success, non-zero on error).
    """
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    _configure_logging(args.verbose)

    try:
        if args.command == "run":
            return _handle_run(args)
        if args.command == "inspect":
            return _handle_inspect(args.run_dir)
    except exceptions.LocalAlphaEvolveError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
