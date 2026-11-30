# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 local-alphaevolve contributors.
# Inspired by Google DeepMind's alphaevolve (Copyright 2026 Google LLC,
# Apache License 2.0).
# Adapted in part from Google Research's ERA (Copyright 2026 Google LLC,
# Apache License 2.0).

"""Evolutionary controller orchestrating sampling, mutation, and evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import concurrent.futures
import dataclasses
import logging
import math
import pathlib
import signal
import threading
import time
from typing import Any

from local_alphaevolve import archive
from local_alphaevolve import config
from local_alphaevolve import evaluator as evaluator_module
from local_alphaevolve import exceptions
from local_alphaevolve import llm
from local_alphaevolve import models
from local_alphaevolve import patching
from local_alphaevolve import prompting
from local_alphaevolve import storage
from local_alphaevolve.llm import base as llm_base

logger = logging.getLogger(__name__)

_MAX_RECENT_FAILURES = 5
_PROMPT_RECENT_FAILURES = 2
_MAX_PARENT_OUTCOMES = 3
_CHECKPOINT_VERSION = 1


def _utc_now_iso() -> str:
    """Returns the current UTC timestamp in ISO-8601 format."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _default_stats() -> dict[str, int]:
    """Returns a fresh zero-initialized run statistics dictionary."""
    return {
        "evaluated": 0,
        "accepted": 0,
        "failed_eval": 0,
        "patch_errors": 0,
        "syntax_errors": 0,
        "llm_errors": 0,
    }


def _compute_reward(
    eval_result: models.EvalResult,
    parent_score: float,
    best_score: float,
) -> float:
    """Computes a bounded ``[0.0, 1.0]`` bandit reward for an evaluation.

    Args:
        eval_result: Evaluation result for the mutated candidate.
        parent_score: Primary score of the parent candidate.
        best_score: Global best score prior to registering this candidate.

    Returns:
        Scalar reward in ``[0.0, 1.0]`` suitable for UCB1 bandit updates.
    """
    if not eval_result.passed or not math.isfinite(eval_result.score):
        return 0.0
    if not math.isfinite(best_score) or eval_result.score > best_score:
        return 1.0
    if not math.isfinite(parent_score) or eval_result.score > parent_score:
        return 0.75
    return 0.25


def _resolve_seed_path(task_config: config.TaskConfig) -> pathlib.Path:
    """Resolves the seed program path from a task configuration.

    Args:
        task_config: Active task configuration.

    Returns:
        Resolved path to the seed program file.

    Raises:
        exceptions.ConfigError: If the resolved seed file does not exist.
    """
    seed_path = pathlib.Path(task_config.seed_program_path)
    if not seed_path.is_absolute() and not seed_path.exists():
        if task_config.task_dir:
            seed_path = pathlib.Path(task_config.task_dir) / seed_path
    if not seed_path.is_file():
        raise exceptions.ConfigError(
            f"Seed program file not found: {seed_path}"
        )
    return seed_path


def _payload_latency(payload: models.MutationPayload | None) -> float:
    """Returns wall-clock latency from a payload, or ``0.0`` when absent."""
    return payload.latency_seconds if payload is not None else 0.0


def _new_engine_bucket() -> dict[str, Any]:
    """Creates a fresh accumulator for one engine's trace performance."""
    return {
        "calls": 0,
        "evaluated": 0,
        "accepted": 0,
        "errors": 0,
        "total_latency_seconds": 0.0,
        "total_reward": 0.0,
        "best_score": None,
    }


def _update_engine_bucket(
    bucket: dict[str, Any],
    record: models.TraceRecord,
    reward: float,
) -> None:
    """Accumulates one non-seed trace record into its engine bucket."""
    bucket["calls"] += 1
    latency = float(record.latency_seconds)
    if math.isfinite(latency) and latency > 0.0:
        bucket["total_latency_seconds"] += latency
    bucket["total_reward"] += reward
    if record.eval_result is not None:
        bucket["evaluated"] += 1
        if record.eval_result.passed and math.isfinite(
            record.eval_result.score
        ):
            prev = bucket["best_score"]
            if prev is None or record.eval_result.score > prev:
                bucket["best_score"] = float(record.eval_result.score)
    if record.status == "accepted":
        bucket["accepted"] += 1
    elif record.status in (
        "llm_error",
        "patch_error",
        "syntax_error",
        "eval_failed",
    ):
        bucket["errors"] += 1


def _finalize_engine_bucket(
    bucket: Mapping[str, Any],
) -> dict[str, float | int | None]:
    """Computes summary averages and reward/minute for one engine bucket."""
    calls = int(bucket["calls"])
    total_latency = float(bucket["total_latency_seconds"])
    total_reward = float(bucket["total_reward"])
    avg_latency = total_latency / calls if calls > 0 else 0.0
    mean_reward = total_reward / calls if calls > 0 else 0.0
    reward_per_min = (
        (total_reward * 60.0) / total_latency if total_latency > 0.0 else None
    )
    return {
        "calls": calls,
        "evaluated": int(bucket["evaluated"]),
        "accepted": int(bucket["accepted"]),
        "errors": int(bucket["errors"]),
        "avg_latency_seconds": avg_latency,
        "total_latency_seconds": total_latency,
        "best_score": bucket["best_score"],
        "mean_reward": mean_reward,
        "reward_per_minute": reward_per_min,
    }


def summarize_engine_performance(
    traces: Sequence[models.TraceRecord],
) -> dict[str, dict[str, float | int | None]]:
    """Computes per-engine latency, acceptance, and reward/minute metrics.

    Replays ``traces`` in iteration order to derive bandit rewards relative to
    the parent and running best score, aggregating per-arm latency and
    ``reward_per_minute`` while excluding the initial ``"seed"`` entry.

    Args:
        traces: Sequence of ``TraceRecord`` objects from a run.

    Returns:
        Mapping from ``engine_name`` to performance metrics containing
        ``calls``, ``evaluated``, ``accepted``, ``errors``,
        ``avg_latency_seconds``, ``total_latency_seconds``, ``best_score``,
        ``mean_reward``, and ``reward_per_minute``.
    """
    buckets: dict[str, dict[str, Any]] = {}
    scores_by_id: dict[str, float] = {}
    running_best = float("-inf")
    ordered = sorted(traces, key=lambda item: item.iteration)
    for record in ordered:
        eval_res = record.eval_result
        passed_score = (
            eval_res.score
            if eval_res is not None
            and eval_res.passed
            and math.isfinite(eval_res.score)
            else None
        )
        if record.status != "seed" and record.engine_name:
            parent_score = (
                scores_by_id.get(record.parent_id, float("-inf"))
                if record.parent_id is not None
                else float("-inf")
            )
            reward = (
                _compute_reward(eval_res, parent_score, running_best)
                if eval_res is not None
                else 0.0
            )
            bucket = buckets.setdefault(
                record.engine_name, _new_engine_bucket()
            )
            _update_engine_bucket(bucket, record, reward)
        if passed_score is not None:
            if record.candidate_id is not None:
                scores_by_id[record.candidate_id] = passed_score
            if not math.isfinite(running_best) or passed_score > running_best:
                running_best = passed_score
    return {
        name: _finalize_engine_bucket(buckets[name]) for name in sorted(buckets)
    }


def _parse_parent_outcomes(
    raw_outcomes: Any,
) -> dict[str, list[models.TraceRecord]]:
    """Deserializes bounded per-parent sibling trace lists from a checkpoint."""
    restored: dict[str, list[models.TraceRecord]] = {}
    if not isinstance(raw_outcomes, Mapping):
        return restored
    for parent_id, raw_records in raw_outcomes.items():
        if not isinstance(raw_records, list):
            continue
        restored[str(parent_id)] = [
            models.TraceRecord.from_dict(item)
            for item in raw_records
            if isinstance(item, Mapping)
        ][-_MAX_PARENT_OUTCOMES:]
    return restored


@dataclasses.dataclass
class _IterationWorkItem:
    """Prepared inputs for a single evolutionary iteration."""

    iteration: int
    worker_index: int
    parent: models.ProgramCandidate
    island_id: int
    prompt: str
    use_json_schema: bool
    routing_context: llm_base.RoutingContext
    virtual_loss_applied: bool = False


@dataclasses.dataclass
class _IterationOutcome:
    """Worker output for a single evolutionary iteration."""

    work_item: _IterationWorkItem
    status: str
    payload: models.MutationPayload | None = None
    mutated_code: str | None = None
    diff_applied: str = ""
    eval_result: models.EvalResult | None = None
    error: str | None = None


class EvolutionController:
    """Coordinates evolutionary search, evaluation, persistence, and resume.

    Attributes:
        task_config: Task and algorithm configuration for the run.
        run_dir: Directory storing traces, checkpoints, and best programs.
        storage: Persistent storage helper managing atomic run artifacts.
        archive: Population archive managing islands, elites, MAP-Elites, and
            ERA PUCT tree search.
        prompt_sampler: Seeded diagnostic prompt builder.
        engine: LLM mutation backend or ensemble.
        evaluator: Subprocess candidate evaluator.
    """

    def __init__(
        self,
        task_config: config.TaskConfig,
        run_dir: pathlib.Path,
        engine: llm_base.LLMEngine | None = None,
        evaluator: evaluator_module.SubprocessEvaluator | None = None,
    ) -> None:
        """Initializes an evolutionary controller for a task and run directory.

        Args:
            task_config: Loaded task configuration.
            run_dir: Output directory for run artifacts and checkpoints.
            engine: Optional pre-constructed LLM engine; created from
                ``task_config`` when omitted.
            evaluator: Optional pre-constructed evaluator; created from
                ``task_config`` when omitted.
        """
        self.task_config = task_config
        self.run_dir = pathlib.Path(run_dir)
        self.storage = storage.RunStorage(self.run_dir)
        self.archive = archive.ProgramArchive(
            task_config.archive,
            seed=task_config.evolution.seed,
        )
        self.prompt_sampler = prompting.PromptSampler(
            seed=task_config.evolution.seed,
            evolve_entire_file=task_config.evolution.evolve_entire_file,
            prompt_style=task_config.evolution.prompt_style,
        )
        self.engine = (
            engine
            if engine is not None
            else llm.create_engine(
                task_config,
                seed=task_config.evolution.seed,
            )
        )
        task_dir = (
            pathlib.Path(task_config.task_dir)
            if task_config.task_dir
            else pathlib.Path(".")
        )
        self.evaluator = (
            evaluator
            if evaluator is not None
            else evaluator_module.SubprocessEvaluator(
                task_config.evaluator,
                task_dir=task_dir,
            )
        )
        self._init_runtime_state()

    def _init_runtime_state(self) -> None:
        """Initializes mutable run tracking counters and bounded memories."""
        self._seed_initialized = False
        self._next_iteration = 1
        self._recent_failures: list[models.TraceRecord] = []
        self._parent_outcomes: dict[str, list[models.TraceRecord]] = {}
        self._tried_ideas_count = 0
        self._stats: dict[str, int] = _default_stats()
        self._stagnant_iterations = 0
        self._recent_failure_streak = 0
        self._elapsed_wall_time_seconds = 0.0
        self._stop_reason: str | None = None
        self._stop_requested = False
        self._run_start_monotonic: float | None = None
        self._run_base_elapsed = 0.0

    @classmethod
    def resume(
        cls,
        run_dir: pathlib.Path,
        additional_iterations: int | None = None,
        engine: llm_base.LLMEngine | None = None,
        evaluator: evaluator_module.SubprocessEvaluator | None = None,
        task_config: config.TaskConfig | None = None,
    ) -> EvolutionController:
        """Restores a controller from an existing checkpoint on disk.

        Args:
            run_dir: Existing run directory containing ``task_config.json`` and
                ``checkpoint.json``.
            additional_iterations: Optional number of extra iterations to run
                beyond the completed iteration count in the checkpoint.
            engine: Optional replacement LLM engine whose state will be loaded
                from ``checkpoint.json``.
            evaluator: Optional replacement subprocess evaluator.
            task_config: Optional pre-loaded/overridden task configuration. When
                omitted, loads ``task_config.json`` from ``run_dir``.

        Returns:
            Restored ``EvolutionController`` ready for ``.run()``.

        Raises:
            exceptions.ConfigError: If ``checkpoint.json`` or
                ``task_config.json`` is missing or malformed.
        """
        run_path = pathlib.Path(run_dir)
        run_storage = storage.RunStorage(run_path)
        checkpoint = run_storage.load_checkpoint()
        if checkpoint is None:
            raise exceptions.ConfigError(
                f"No checkpoint.json found in run directory: {run_path}"
            )

        loaded_config = (
            task_config
            if task_config is not None
            else run_storage.load_task_config()
        )
        controller = cls(
            task_config=loaded_config,
            run_dir=run_path,
            engine=engine,
            evaluator=evaluator,
        )
        controller.load_checkpoint_state(checkpoint)

        if additional_iterations is not None:
            if additional_iterations < 0:
                raise ValueError(
                    "additional_iterations must be non-negative: "
                    f"{additional_iterations=}"
                )
            controller.task_config.evolution.max_iterations = (
                controller.completed_iterations + additional_iterations
            )
            controller.storage.save_task_config(controller.task_config)

        return controller

    @property
    def next_iteration(self) -> int:
        """One-based index of the next evolution iteration to run."""
        return self._next_iteration

    @property
    def completed_iterations(self) -> int:
        """Number of evolution iterations completed so far."""
        return max(0, self._next_iteration - 1)

    @property
    def stop_reason(self) -> str | None:
        """Reason the most recent run terminated, or None if not stopped."""
        return self._stop_reason

    def request_stop(self) -> None:
        """Requests a clean stop after the current iteration commits."""
        self._stop_requested = True

    def _handle_stop_signal(self, signum: int, frame: Any) -> None:
        """Signal handler setting a graceful stop flag for SIGINT/SIGTERM."""
        del signum, frame  # Unused.
        self._stop_requested = True

    def _current_elapsed_seconds(self) -> float:
        """Returns cumulative wall-clock runtime across the run and resumes."""
        if self._run_start_monotonic is None:
            return self._elapsed_wall_time_seconds
        return self._run_base_elapsed + (
            time.monotonic() - self._run_start_monotonic
        )

    def load_checkpoint_state(self, checkpoint: Mapping[str, Any]) -> None:
        """Restores archive, RNG, engine, and stats state from checkpoint.

        Args:
            checkpoint: Parsed ``checkpoint.json`` mapping.
        """
        archive_state = checkpoint.get("archive_state")
        if isinstance(archive_state, Mapping):
            self.archive = archive.ProgramArchive.from_state(
                archive_state,
                self.task_config.archive,
            )

        prompt_state = checkpoint.get("prompt_rng_state")
        if isinstance(prompt_state, Mapping):
            self.prompt_sampler = prompting.PromptSampler.from_state(
                prompt_state
            )
            self.prompt_sampler.prompt_style = (
                self.task_config.evolution.prompt_style
            )
        elif isinstance(prompt_state, list):
            self.prompt_sampler.set_rng_state(prompt_state)

        engine_state = checkpoint.get("engine_state")
        if isinstance(engine_state, Mapping):
            self.engine.load_state(engine_state)

        self._restore_counters_and_memory(checkpoint)

    def _restore_counters_and_memory(
        self,
        checkpoint: Mapping[str, Any],
    ) -> None:
        """Restores scalar counters, failures, sibling outcomes, and stats."""
        self._seed_initialized = bool(checkpoint.get("seed_initialized", True))
        self._next_iteration = int(checkpoint.get("next_iteration", 1))
        self._stagnant_iterations = int(
            checkpoint.get("stagnant_iterations", 0)
        )
        self._recent_failure_streak = int(
            checkpoint.get("recent_failure_streak", 0)
        )
        self._tried_ideas_count = int(checkpoint.get("tried_ideas_count", 0))
        self._elapsed_wall_time_seconds = float(
            checkpoint.get("elapsed_wall_time_seconds", 0.0)
        )
        raw_stop_reason = checkpoint.get("stop_reason")
        self._stop_reason = (
            str(raw_stop_reason) if raw_stop_reason is not None else None
        )

        raw_failures = checkpoint.get("recent_failures", [])
        self._recent_failures = [
            models.TraceRecord.from_dict(item)
            for item in raw_failures
            if isinstance(item, Mapping)
        ][-_MAX_RECENT_FAILURES:]
        self._parent_outcomes = _parse_parent_outcomes(
            checkpoint.get("parent_outcomes")
        )

        loaded_stats = _default_stats()
        raw_stats = checkpoint.get("stats", {})
        if isinstance(raw_stats, Mapping):
            for key in loaded_stats:
                if key in raw_stats:
                    loaded_stats[key] = int(raw_stats[key])
        self._stats = loaded_stats

    def _should_use_json_schema(self) -> bool:
        """Returns whether prompts request JSON-schema mutation output."""
        if self.task_config.llm_ensemble:
            return any(
                cfg.use_json_schema for cfg in self.task_config.llm_ensemble
            )
        return self.task_config.llm.use_json_schema

    def _resolve_prompt_style(self, iteration: int) -> str:
        """Resolves the effective prompt style for ``iteration``."""
        evo_cfg = self.task_config.evolution
        if evo_cfg.prompt_style != "hybrid":
            return evo_cfg.prompt_style
        is_frontier_step = (
            evo_cfg.frontier_cadence > 0
            and iteration > 0
            and iteration % evo_cfg.frontier_cadence == 0
        )
        if (
            self._stagnant_iterations >= evo_cfg.stagnation_escalation_steps
            or is_frontier_step
        ):
            return "era_plan_rewrite"
        return "alphaevolve"

    def _select_research_idea(self, iteration: int) -> str | None:
        """Selects and consumes the next untried research idea when due."""
        ideas = self.task_config.research_ideas
        if self._tried_ideas_count >= len(ideas):
            return None
        evo_cfg = self.task_config.evolution
        should_assign = (
            iteration <= len(ideas)
            or self._stagnant_iterations >= evo_cfg.stagnation_escalation_steps
        )
        if not should_assign:
            return None
        idea = ideas[self._tried_ideas_count]
        self._tried_ideas_count += 1
        return idea

    def _save_checkpoint(self) -> None:
        """Atomically writes the current controller state to checkpoint.json."""
        self._elapsed_wall_time_seconds = self._current_elapsed_seconds()
        serialized_outcomes = {
            parent_id: [
                record.to_dict() for record in records[-_MAX_PARENT_OUTCOMES:]
            ]
            for parent_id, records in self._parent_outcomes.items()
        }
        state: dict[str, Any] = {
            "version": _CHECKPOINT_VERSION,
            "seed_initialized": self._seed_initialized,
            "next_iteration": self._next_iteration,
            "stagnant_iterations": self._stagnant_iterations,
            "recent_failure_streak": self._recent_failure_streak,
            "tried_ideas_count": self._tried_ideas_count,
            "elapsed_wall_time_seconds": self._elapsed_wall_time_seconds,
            "stop_reason": self._stop_reason,
            "archive_state": self.archive.to_state(),
            "prompt_rng_state": self.prompt_sampler.to_state(),
            "engine_state": self.engine.to_state(),
            "recent_failures": [
                record.to_dict()
                for record in self._recent_failures[-_MAX_RECENT_FAILURES:]
            ],
            "parent_outcomes": serialized_outcomes,
            "stats": dict(self._stats),
        }
        self.storage.save_checkpoint(state)

    def _record_failure(self, record: models.TraceRecord) -> None:
        """Appends a failure trace to the bounded failure memory."""
        self._recent_failures.append(record)
        if len(self._recent_failures) > _MAX_RECENT_FAILURES:
            self._recent_failures = self._recent_failures[
                -_MAX_RECENT_FAILURES:
            ]

    def _record_parent_outcome(
        self,
        parent_id: str | None,
        record: models.TraceRecord,
    ) -> None:
        """Appends a sibling outcome trace for ``parent_id``, capped to 3."""
        if parent_id is None:
            return
        history = self._parent_outcomes.setdefault(parent_id, [])
        history.append(record)
        if len(history) > _MAX_PARENT_OUTCOMES:
            self._parent_outcomes[parent_id] = history[-_MAX_PARENT_OUTCOMES:]

    def _build_seed_artifacts(
        self,
        seed_code: str,
        seed_eval: models.EvalResult,
        timestamp: str,
    ) -> tuple[models.ProgramCandidate, models.TraceRecord]:
        """Creates the initial seed candidate and trace record."""
        seed_candidate = models.ProgramCandidate(
            program_id="seed",
            code=seed_code,
            eval_result=seed_eval,
            parent_id=None,
            island_id=0,
            generation=0,
            iteration=0,
            rationale="Seed program",
            engine_name="seed",
            created_at=timestamp,
        )
        trace = models.TraceRecord(
            iteration=0,
            status="seed",
            parent_id=None,
            candidate_id="seed",
            island_id=0,
            engine_name="seed",
            prompt="",
            raw_response="",
            rationale="Seed program",
            diff_applied="",
            eval_result=seed_eval,
            error=seed_eval.error,
            timestamp=timestamp,
        )
        return (seed_candidate, trace)

    def _initialize_seed(self) -> None:
        """Evaluates and registers the seed program for a fresh run."""
        seed_path = _resolve_seed_path(self.task_config)
        seed_code = seed_path.read_text(encoding="utf-8")
        self.storage.save_task_config(self.task_config)

        logger.info("Evaluating seed program from %s", seed_path)
        seed_eval = self.evaluator.evaluate(seed_code, worker_index=0)
        seed_candidate, trace = self._build_seed_artifacts(
            seed_code, seed_eval, _utc_now_iso()
        )
        self.archive.add(seed_candidate)
        self.storage.save_best_program(seed_code)
        self.storage.append_trace(trace)
        if not seed_eval.passed:
            self._record_failure(trace)

        self._seed_initialized = True
        self._next_iteration = 1
        self._save_checkpoint()
        logger.info(
            "Seed evaluated: passed=%s score=%.6f",
            seed_eval.passed,
            seed_eval.score,
        )
        if not seed_eval.passed:
            raise exceptions.EvaluationError(
                "Seed program failed evaluation: "
                f"{seed_eval.error or seed_eval.diagnostics}"
            )

    def _prepare_work_item(
        self,
        iteration: int,
        worker_index: int,
    ) -> _IterationWorkItem:
        """Samples parent/inspirations and builds the diagnostic prompt."""
        parent, inspirations, island_id = (
            self.archive.sample_parent_and_inspirations()
        )
        virtual_loss_applied = False
        if self.task_config.evolution.max_workers > 1:
            self.archive.apply_virtual_loss(parent.program_id)
            virtual_loss_applied = True

        sibling_outcomes = self._parent_outcomes.get(parent.program_id, [])
        research_idea = self._select_research_idea(iteration)
        effective_prompt_style = self._resolve_prompt_style(iteration)
        use_json_schema = self._should_use_json_schema()
        prompt = self.prompt_sampler.build_prompt(
            problem_description=self.task_config.problem_description,
            parent=parent,
            inspirations=inspirations,
            use_json_schema=use_json_schema,
            recent_failures=self._recent_failures[-_PROMPT_RECENT_FAILURES:],
            sibling_outcomes=sibling_outcomes,
            research_idea=research_idea,
            prompt_style_override=effective_prompt_style,
        )
        routing_context = llm_base.RoutingContext(
            iteration=iteration,
            stagnant_iterations=self._stagnant_iterations,
            recent_failure_streak=self._recent_failure_streak,
            island_id=island_id,
        )
        return _IterationWorkItem(
            iteration=iteration,
            worker_index=worker_index,
            parent=parent,
            island_id=island_id,
            prompt=prompt,
            use_json_schema=use_json_schema,
            routing_context=routing_context,
            virtual_loss_applied=virtual_loss_applied,
        )

    def _log_llm_call(
        self,
        work_item: _IterationWorkItem,
        payload: models.MutationPayload | None = None,
        error: str | None = None,
    ) -> None:
        """Persists a single LLM request/response log entry."""
        record: dict[str, Any] = {
            "iteration": work_item.iteration,
            "parent_id": work_item.parent.program_id,
            "island_id": work_item.island_id,
            "prompt": work_item.prompt,
        }
        if payload is not None:
            record["response"] = payload.to_dict()
        if error is not None:
            record["error"] = error
        self.storage.save_llm_call_log(work_item.iteration, record)

    def _apply_and_evaluate(
        self,
        work_item: _IterationWorkItem,
        payload: models.MutationPayload,
    ) -> _IterationOutcome:
        """Applies a mutation payload, validates syntax, and runs evaluator."""
        try:
            mutated_code, diff_applied = patching.apply_mutation(
                work_item.parent.code,
                payload,
                evolve_entire_file=self.task_config.evolution.evolve_entire_file,
            )
        except exceptions.SyntaxValidationError as exc:
            return _IterationOutcome(
                work_item=work_item,
                status="syntax_error",
                payload=payload,
                error=str(exc),
            )
        except exceptions.PatchError as exc:
            return _IterationOutcome(
                work_item=work_item,
                status="patch_error",
                payload=payload,
                error=str(exc),
            )

        eval_result = self.evaluator.evaluate(
            mutated_code,
            worker_index=work_item.worker_index,
        )
        return _IterationOutcome(
            work_item=work_item,
            status="evaluated",
            payload=payload,
            mutated_code=mutated_code,
            diff_applied=diff_applied,
            eval_result=eval_result,
            error=eval_result.error,
        )

    def _execute_work_item(
        self,
        work_item: _IterationWorkItem,
    ) -> _IterationOutcome:
        """Runs LLM generation, patching, syntax validation, and evaluation."""
        self.engine.set_routing_context(work_item.routing_context)
        try:
            payload = self.engine.generate(
                work_item.prompt,
                use_json_schema=work_item.use_json_schema,
            )
        except exceptions.LLMBackendError as exc:
            self._log_llm_call(work_item, error=str(exc))
            return _IterationOutcome(
                work_item=work_item,
                status="llm_error",
                error=str(exc),
            )

        self._log_llm_call(work_item, payload=payload)
        return self._apply_and_evaluate(work_item, payload)

    def _commit_llm_error(
        self,
        outcome: _IterationOutcome,
        engine_name: str,
        timestamp: str,
    ) -> None:
        """Commits an iteration that failed during LLM generation."""
        work_item = outcome.work_item
        iteration = work_item.iteration
        self._stats["llm_errors"] += 1
        self._stagnant_iterations += 1
        self._recent_failure_streak += 1
        trace = models.TraceRecord(
            iteration=iteration,
            status="llm_error",
            parent_id=work_item.parent.program_id,
            candidate_id=None,
            island_id=work_item.island_id,
            engine_name=engine_name,
            prompt=work_item.prompt,
            raw_response="",
            rationale="",
            diff_applied="",
            eval_result=None,
            error=outcome.error,
            timestamp=timestamp,
        )
        self._record_failure(trace)
        self.storage.append_trace(trace)
        self._next_iteration = iteration + 1
        self._save_checkpoint()
        logger.warning(
            "Iteration %d failed with LLM error: %s",
            iteration,
            outcome.error,
        )

    def _commit_patch_or_syntax_error(
        self,
        outcome: _IterationOutcome,
        engine_name: str,
        raw_response: str,
        rationale: str,
        timestamp: str,
    ) -> None:
        """Commits an iteration rejected due to patch or syntax errors."""
        work_item = outcome.work_item
        iteration = work_item.iteration
        parent_id = work_item.parent.program_id
        stat_key = (
            "syntax_errors"
            if outcome.status == "syntax_error"
            else "patch_errors"
        )
        self._stats[stat_key] += 1
        self._stagnant_iterations += 1
        self._recent_failure_streak += 1
        self.engine.record_outcome(engine_name, 0.0)
        self.archive.record_failed_expansion(parent_id)
        trace = models.TraceRecord(
            iteration=iteration,
            status=outcome.status,
            parent_id=parent_id,
            candidate_id=None,
            island_id=work_item.island_id,
            engine_name=engine_name,
            prompt=work_item.prompt,
            raw_response=raw_response,
            rationale=rationale,
            diff_applied="",
            eval_result=None,
            error=outcome.error,
            timestamp=timestamp,
            latency_seconds=_payload_latency(outcome.payload),
        )
        self._record_failure(trace)
        self._record_parent_outcome(parent_id, trace)
        self.storage.append_trace(trace)
        self._next_iteration = iteration + 1
        self._save_checkpoint()
        logger.info(
            "Iteration %d rejected (%s): %s",
            iteration,
            outcome.status,
            outcome.error,
        )

    def _register_evaluated_candidate(
        self,
        work_item: _IterationWorkItem,
        eval_result: models.EvalResult,
        mutated_code: str,
        previous_best_score: float,
        rationale: str,
        engine_name: str,
        timestamp: str,
    ) -> tuple[str, str | None]:
        """Registers a passed or failed evaluated candidate in the archive."""
        if not eval_result.passed:
            self._stats["failed_eval"] += 1
            self._stagnant_iterations += 1
            self._recent_failure_streak += 1
            self.archive.record_failed_expansion(work_item.parent.program_id)
            return ("eval_failed", None)

        self._recent_failure_streak = 0
        improved_global_best = math.isfinite(eval_result.score) and (
            not math.isfinite(previous_best_score)
            or eval_result.score > previous_best_score
        )
        if improved_global_best:
            self._stagnant_iterations = 0
        else:
            self._stagnant_iterations += 1

        candidate_id = f"cand_{work_item.iteration:05d}"
        candidate = models.ProgramCandidate(
            program_id=candidate_id,
            code=mutated_code,
            eval_result=eval_result,
            parent_id=work_item.parent.program_id,
            island_id=work_item.island_id,
            generation=work_item.parent.generation + 1,
            iteration=work_item.iteration,
            rationale=rationale,
            engine_name=engine_name,
            created_at=timestamp,
        )
        accepted = self.archive.add(candidate)
        if accepted:
            self._stats["accepted"] += 1
        final_status = "accepted" if accepted else "duplicate"

        current_best = self.archive.get_best()
        if current_best is not None and current_best.program_id == candidate_id:
            self.storage.save_best_program(current_best.code)
        return (final_status, candidate_id)

    def _persist_evaluated_trace(
        self,
        outcome: _IterationOutcome,
        final_status: str,
        candidate_id: str | None,
        engine_name: str,
        raw_response: str,
        rationale: str,
        timestamp: str,
    ) -> None:
        """Records sibling/failure memory, appends trace, and checkpoints."""
        work_item = outcome.work_item
        eval_result = outcome.eval_result
        if eval_result is None:
            raise RuntimeError(
                f"Iteration {work_item.iteration} missing evaluation result."
            )
        trace = models.TraceRecord(
            iteration=work_item.iteration,
            status=final_status,
            parent_id=work_item.parent.program_id,
            candidate_id=candidate_id,
            island_id=work_item.island_id,
            engine_name=engine_name,
            prompt=work_item.prompt,
            raw_response=raw_response,
            rationale=rationale,
            diff_applied=outcome.diff_applied,
            eval_result=eval_result,
            error=eval_result.error,
            timestamp=timestamp,
            latency_seconds=_payload_latency(outcome.payload),
        )
        self._record_parent_outcome(work_item.parent.program_id, trace)
        if not eval_result.passed:
            self._record_failure(trace)
        self.storage.append_trace(trace)
        self._next_iteration = work_item.iteration + 1
        self._save_checkpoint()
        logger.info(
            "Iteration %d [%s]: score=%.6f parent=%s engine=%s",
            work_item.iteration,
            final_status,
            eval_result.score,
            work_item.parent.program_id,
            engine_name,
        )

    def _commit_evaluated(
        self,
        outcome: _IterationOutcome,
        engine_name: str,
        raw_response: str,
        rationale: str,
        timestamp: str,
    ) -> None:
        """Commits an evaluated candidate outcome, trace, and checkpoint."""
        work_item = outcome.work_item
        eval_result = outcome.eval_result
        mutated_code = outcome.mutated_code
        if eval_result is None or mutated_code is None:
            raise RuntimeError(
                f"Iteration {work_item.iteration} missing eval result or code."
            )

        self._stats["evaluated"] += 1
        prev_best = self.archive.get_best()
        prev_best_score = (
            prev_best.eval_result.score
            if prev_best is not None
            else float("-inf")
        )
        reward = _compute_reward(
            eval_result,
            work_item.parent.eval_result.score,
            prev_best_score,
        )
        self.engine.record_outcome(engine_name, reward)

        final_status, candidate_id = self._register_evaluated_candidate(
            work_item,
            eval_result,
            mutated_code,
            prev_best_score,
            rationale,
            engine_name,
            timestamp,
        )
        self._persist_evaluated_trace(
            outcome,
            final_status,
            candidate_id,
            engine_name,
            raw_response,
            rationale,
            timestamp,
        )

    def _commit_outcome(self, outcome: _IterationOutcome) -> None:
        """Commits an iteration outcome to archive, traces, and checkpoint."""
        work_item = outcome.work_item
        if work_item.virtual_loss_applied:
            self.archive.revert_virtual_loss(work_item.parent.program_id)
            work_item.virtual_loss_applied = False

        timestamp = _utc_now_iso()
        payload = outcome.payload
        engine_name = (
            payload.engine_name
            if payload is not None and payload.engine_name
            else self.engine.name
        )
        raw_response = payload.raw_text if payload is not None else ""
        rationale = payload.rationale if payload is not None else ""

        if outcome.status == "llm_error":
            self._commit_llm_error(outcome, engine_name, timestamp)
            return
        if outcome.status in ("syntax_error", "patch_error"):
            self._commit_patch_or_syntax_error(
                outcome, engine_name, raw_response, rationale, timestamp
            )
            return
        self._commit_evaluated(
            outcome, engine_name, raw_response, rationale, timestamp
        )

    def _check_stop_reason(
        self,
        target_iterations: int | None,
    ) -> str | None:
        """Evaluates configured stopping criteria and returns stop reason."""
        if self._stop_requested:
            return "interrupted"
        if (
            target_iterations is not None
            and self._next_iteration > target_iterations
        ):
            return "max_iterations"
        target_score = self.task_config.evolution.target_score
        if target_score is not None:
            best = self.archive.get_best()
            if (
                best is not None
                and best.eval_result.passed
                and math.isfinite(best.eval_result.score)
                and best.eval_result.score >= target_score
            ):
                return "target_score"
        max_stagnant = self.task_config.evolution.max_stagnant_iterations
        if (
            max_stagnant is not None
            and self._stagnant_iterations >= max_stagnant
        ):
            return "max_stagnant_iterations"
        max_wall = self.task_config.evolution.max_wall_time_seconds
        if max_wall is not None and self._current_elapsed_seconds() >= max_wall:
            return "max_wall_time"
        return None

    def _resolve_target_iterations(
        self,
        additional_iterations: int | None,
    ) -> int | None:
        """Resolves the target iteration count and updates config when added."""
        if additional_iterations is None:
            return self.task_config.evolution.max_iterations
        if additional_iterations < 0:
            raise ValueError(
                "additional_iterations must be non-negative: "
                f"{additional_iterations=}"
            )
        next_target = self.completed_iterations + additional_iterations
        current_max = self.task_config.evolution.max_iterations
        self.task_config.evolution.max_iterations = (
            max(current_max, next_target)
            if current_max is not None
            else next_target
        )
        self.storage.save_task_config(self.task_config)
        return next_target

    def _run_sequential(self, target_iterations: int | None) -> None:
        """Executes single-worker iterations until a stop condition fires."""
        while True:
            reason = self._check_stop_reason(target_iterations)
            if reason is not None:
                self._stop_reason = reason
                return
            work_item = self._prepare_work_item(
                iteration=self._next_iteration,
                worker_index=0,
            )
            outcome = self._execute_work_item(work_item)
            self._commit_outcome(outcome)

    def _run_parallel(
        self,
        target_iterations: int | None,
        max_workers: int,
    ) -> None:
        """Executes multi-worker batches with PUCT virtual-loss cleanup."""
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
        ) as executor:
            while True:
                reason = self._check_stop_reason(target_iterations)
                if reason is not None:
                    self._stop_reason = reason
                    return
                if target_iterations is None:
                    batch_size = max_workers
                else:
                    remaining = target_iterations - self._next_iteration + 1
                    batch_size = min(max_workers, remaining)
                batch_items = [
                    self._prepare_work_item(
                        iteration=self._next_iteration + offset,
                        worker_index=offset,
                    )
                    for offset in range(batch_size)
                ]
                try:
                    futures = [
                        executor.submit(self._execute_work_item, item)
                        for item in batch_items
                    ]
                    for future in futures:
                        self._commit_outcome(future.result())
                finally:
                    for item in batch_items:
                        if item.virtual_loss_applied:
                            self.archive.revert_virtual_loss(
                                item.parent.program_id
                            )
                            item.virtual_loss_applied = False

    def _install_stop_signals(self) -> tuple[bool, Any, Any]:
        """Installs graceful SIGINT/SIGTERM handlers on the main thread."""
        if threading.current_thread() is not threading.main_thread():
            return (False, None, None)
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, self._handle_stop_signal)
        signal.signal(signal.SIGTERM, self._handle_stop_signal)
        return (True, prev_sigint, prev_sigterm)

    def run(
        self,
        additional_iterations: int | None = None,
    ) -> models.ProgramCandidate | None:
        """Executes evolutionary search until any stopping criterion triggers.

        Supports fixed iteration budgets, unlimited iteration runs bounded by
        wall time / target score / stagnation limits, and graceful SIGINT or
        SIGTERM interruption with atomic checkpoint persistence.

        Args:
            additional_iterations: Optional number of iterations to execute on
                top of already completed iterations. When omitted, runs until
                ``task_config.evolution.max_iterations`` (if set) or another
                stopping criterion triggers.

        Returns:
            The best ``ProgramCandidate`` in the archive after the run, or
            ``None`` if no candidates exist.
        """
        if not self._seed_initialized:
            existing_checkpoint = self.storage.load_checkpoint()
            if existing_checkpoint is not None:
                self.load_checkpoint_state(existing_checkpoint)
            else:
                self._initialize_seed()

        target_iterations = self._resolve_target_iterations(
            additional_iterations
        )
        self._stop_requested = False
        self._stop_reason = None
        self._run_base_elapsed = self._elapsed_wall_time_seconds
        self._run_start_monotonic = time.monotonic()
        installed_signals, prev_sigint, prev_sigterm = (
            self._install_stop_signals()
        )
        try:
            max_workers = max(1, self.task_config.evolution.max_workers)
            if max_workers == 1:
                self._run_sequential(target_iterations)
            else:
                self._run_parallel(target_iterations, max_workers)
            self._save_checkpoint()
        finally:
            self._elapsed_wall_time_seconds = self._current_elapsed_seconds()
            self._run_start_monotonic = None
            if installed_signals:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)

        logger.info(
            "Evolution stopped (%s) after %d iterations (%.2fs elapsed).",
            self._stop_reason,
            self.completed_iterations,
            self._elapsed_wall_time_seconds,
        )
        return self.archive.get_best()

    def get_summary(self) -> dict[str, Any]:
        """Returns a compact dictionary summarizing run progress and best score.

        Returns:
            Summary dictionary with run paths, iteration counts, stopping
            metadata, archive sizes, best program details, and statistics.
        """
        best = self.archive.get_best()
        best_path = self.run_dir / "best_program.py"
        return {
            "task_name": self.task_config.name,
            "run_dir": str(self.run_dir),
            "completed_iterations": self.completed_iterations,
            "max_iterations": self.task_config.evolution.max_iterations,
            "max_wall_time_seconds": (
                self.task_config.evolution.max_wall_time_seconds
            ),
            "target_score": self.task_config.evolution.target_score,
            "max_stagnant_iterations": (
                self.task_config.evolution.max_stagnant_iterations
            ),
            "stagnant_iterations": self._stagnant_iterations,
            "recent_failure_streak": self._recent_failure_streak,
            "elapsed_wall_time_seconds": self._current_elapsed_seconds(),
            "stop_reason": self._stop_reason,
            "archive_size": self.archive.size,
            "pareto_front_size": len(self.archive.get_pareto_front()),
            "best_program_id": best.program_id if best is not None else None,
            "best_score": (
                best.eval_result.score if best is not None else float("-inf")
            ),
            "best_metrics": (
                dict(best.eval_result.metrics) if best is not None else {}
            ),
            "best_program_path": str(best_path) if best_path.exists() else None,
            "stats": dict(self._stats),
            "engine_performance": summarize_engine_performance(
                self.storage.read_traces()
            ),
        }
