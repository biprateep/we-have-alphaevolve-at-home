# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 local-alphaevolve contributors.

"""Evolutionary controller orchestrating sampling, mutation, and evaluation."""

from __future__ import annotations

from collections.abc import Mapping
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
        archive: Population archive managing islands, elites, and MAP-Elites.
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

        self._seed_initialized = False
        self._next_iteration = 1
        self._recent_failures: list[models.TraceRecord] = []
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
        elif isinstance(prompt_state, list):
            self.prompt_sampler.set_rng_state(prompt_state)

        engine_state = checkpoint.get("engine_state")
        if isinstance(engine_state, Mapping):
            self.engine.load_state(engine_state)

        self._seed_initialized = bool(checkpoint.get("seed_initialized", True))
        self._next_iteration = int(checkpoint.get("next_iteration", 1))
        self._stagnant_iterations = int(
            checkpoint.get("stagnant_iterations", 0)
        )
        self._recent_failure_streak = int(
            checkpoint.get("recent_failure_streak", 0)
        )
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

    def _save_checkpoint(self) -> None:
        """Atomically writes the current controller state to checkpoint.json."""
        self._elapsed_wall_time_seconds = self._current_elapsed_seconds()
        state: dict[str, Any] = {
            "version": _CHECKPOINT_VERSION,
            "seed_initialized": self._seed_initialized,
            "next_iteration": self._next_iteration,
            "stagnant_iterations": self._stagnant_iterations,
            "recent_failure_streak": self._recent_failure_streak,
            "elapsed_wall_time_seconds": self._elapsed_wall_time_seconds,
            "stop_reason": self._stop_reason,
            "archive_state": self.archive.to_state(),
            "prompt_rng_state": self.prompt_sampler.to_state(),
            "engine_state": self.engine.to_state(),
            "recent_failures": [
                record.to_dict()
                for record in self._recent_failures[-_MAX_RECENT_FAILURES:]
            ],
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

    def _initialize_seed(self) -> None:
        """Evaluates and registers the seed program for a fresh run."""
        seed_path = _resolve_seed_path(self.task_config)
        seed_code = seed_path.read_text(encoding="utf-8")
        self.storage.save_task_config(self.task_config)

        logger.info("Evaluating seed program from %s", seed_path)
        seed_eval = self.evaluator.evaluate(seed_code, worker_index=0)
        timestamp = _utc_now_iso()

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
        self.archive.add(seed_candidate)

        self.storage.save_best_program(seed_code)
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
        use_json_schema = self._should_use_json_schema()
        prompt = self.prompt_sampler.build_prompt(
            problem_description=self.task_config.problem_description,
            parent=parent,
            inspirations=inspirations,
            use_json_schema=use_json_schema,
            recent_failures=self._recent_failures[-_PROMPT_RECENT_FAILURES:],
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
            self.storage.save_llm_call_log(
                work_item.iteration,
                {
                    "iteration": work_item.iteration,
                    "parent_id": work_item.parent.program_id,
                    "island_id": work_item.island_id,
                    "prompt": work_item.prompt,
                    "error": str(exc),
                },
            )
            return _IterationOutcome(
                work_item=work_item,
                status="llm_error",
                error=str(exc),
            )

        self.storage.save_llm_call_log(
            work_item.iteration,
            {
                "iteration": work_item.iteration,
                "parent_id": work_item.parent.program_id,
                "island_id": work_item.island_id,
                "prompt": work_item.prompt,
                "response": payload.to_dict(),
            },
        )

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

    def _commit_outcome(self, outcome: _IterationOutcome) -> None:
        """Commits an iteration outcome to archive, traces, and checkpoint."""
        work_item = outcome.work_item
        iteration = work_item.iteration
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
            return

        if outcome.status in ("syntax_error", "patch_error"):
            stat_key = (
                "syntax_errors"
                if outcome.status == "syntax_error"
                else "patch_errors"
            )
            self._stats[stat_key] += 1
            self._stagnant_iterations += 1
            self._recent_failure_streak += 1
            self.engine.record_outcome(engine_name, 0.0)
            trace = models.TraceRecord(
                iteration=iteration,
                status=outcome.status,
                parent_id=work_item.parent.program_id,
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
            )
            self._record_failure(trace)
            self.storage.append_trace(trace)
            self._next_iteration = iteration + 1
            self._save_checkpoint()
            logger.info(
                "Iteration %d rejected (%s): %s",
                iteration,
                outcome.status,
                outcome.error,
            )
            return

        eval_result = outcome.eval_result
        mutated_code = outcome.mutated_code
        if eval_result is None or mutated_code is None:
            raise RuntimeError(
                f"Iteration {iteration} missing evaluation result or code."
            )

        self._stats["evaluated"] += 1
        previous_best = self.archive.get_best()
        previous_best_score = (
            previous_best.eval_result.score
            if previous_best is not None
            else float("-inf")
        )
        reward = _compute_reward(
            eval_result=eval_result,
            parent_score=work_item.parent.eval_result.score,
            best_score=previous_best_score,
        )
        self.engine.record_outcome(engine_name, reward)

        candidate_id: str | None = None
        if eval_result.passed:
            self._recent_failure_streak = 0
            improved_global_best = math.isfinite(eval_result.score) and (
                not math.isfinite(previous_best_score)
                or eval_result.score > previous_best_score
            )
            if improved_global_best:
                self._stagnant_iterations = 0
            else:
                self._stagnant_iterations += 1

            candidate_id = f"cand_{iteration:05d}"
            candidate = models.ProgramCandidate(
                program_id=candidate_id,
                code=mutated_code,
                eval_result=eval_result,
                parent_id=work_item.parent.program_id,
                island_id=work_item.island_id,
                generation=work_item.parent.generation + 1,
                iteration=iteration,
                rationale=rationale,
                engine_name=engine_name,
                created_at=timestamp,
            )
            accepted = self.archive.add(candidate)
            if accepted:
                self._stats["accepted"] += 1
            final_status = "accepted" if accepted else "duplicate"

            current_best = self.archive.get_best()
            if (
                current_best is not None
                and current_best.program_id == candidate_id
            ):
                self.storage.save_best_program(current_best.code)
        else:
            self._stats["failed_eval"] += 1
            self._stagnant_iterations += 1
            self._recent_failure_streak += 1
            final_status = "eval_failed"

        trace = models.TraceRecord(
            iteration=iteration,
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
        )
        if not eval_result.passed:
            self._record_failure(trace)
        self.storage.append_trace(trace)
        self._next_iteration = iteration + 1
        self._save_checkpoint()
        logger.info(
            "Iteration %d [%s]: score=%.6f parent=%s engine=%s",
            iteration,
            final_status,
            eval_result.score,
            work_item.parent.program_id,
            engine_name,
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

        completed = self.completed_iterations
        if additional_iterations is not None:
            if additional_iterations < 0:
                raise ValueError(
                    "additional_iterations must be non-negative: "
                    f"{additional_iterations=}"
                )
            next_target = completed + additional_iterations
            target_iterations: int | None = next_target
            current_max = self.task_config.evolution.max_iterations
            self.task_config.evolution.max_iterations = (
                max(current_max, next_target)
                if current_max is not None
                else next_target
            )
            self.storage.save_task_config(self.task_config)
        else:
            target_iterations = self.task_config.evolution.max_iterations

        self._stop_requested = False
        self._stop_reason = None
        self._run_base_elapsed = self._elapsed_wall_time_seconds
        self._run_start_monotonic = time.monotonic()

        installed_signals = False
        prev_sigint: Any = None
        prev_sigterm: Any = None
        if threading.current_thread() is threading.main_thread():
            prev_sigint = signal.getsignal(signal.SIGINT)
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, self._handle_stop_signal)
            signal.signal(signal.SIGTERM, self._handle_stop_signal)
            installed_signals = True

        try:
            max_workers = max(1, self.task_config.evolution.max_workers)
            if max_workers == 1:
                while True:
                    reason = self._check_stop_reason(target_iterations)
                    if reason is not None:
                        self._stop_reason = reason
                        break
                    work_item = self._prepare_work_item(
                        iteration=self._next_iteration,
                        worker_index=0,
                    )
                    outcome = self._execute_work_item(work_item)
                    self._commit_outcome(outcome)
            else:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=max_workers,
                ) as executor:
                    while True:
                        reason = self._check_stop_reason(target_iterations)
                        if reason is not None:
                            self._stop_reason = reason
                            break
                        if target_iterations is None:
                            batch_size = max_workers
                        else:
                            remaining = (
                                target_iterations - self._next_iteration + 1
                            )
                            batch_size = min(max_workers, remaining)
                        batch_items = [
                            self._prepare_work_item(
                                iteration=self._next_iteration + offset,
                                worker_index=offset,
                            )
                            for offset in range(batch_size)
                        ]
                        futures = [
                            executor.submit(self._execute_work_item, item)
                            for item in batch_items
                        ]
                        for future in futures:
                            self._commit_outcome(future.result())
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
        }
