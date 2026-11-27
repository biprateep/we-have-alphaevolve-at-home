# Copyright 2026 local-alphaevolve contributors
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

"""Deterministic evaluator for 10D multimodal black-box optimization."""

from collections.abc import Callable
import dataclasses
import importlib.util
import math
import pathlib
import time
from typing import Any

import numpy as np
import numpy.typing as npt

DIMENSIONS = 10
EVAL_BUDGET = 1000
SEEDS_PER_FUNCTION = 2
BOUNDS_TOLERANCE = 1e-9
LOG_EPSILON = 1e-6


@dataclasses.dataclass(frozen=True)
class _BenchmarkProblem:
    """One shifted 10D optimization benchmark instance.

    Attributes:
      family: Benchmark function family name.
      seed: Deterministic optimizer seed for this instance.
      lower: Lower box bounds of shape ``(10,)``.
      upper: Upper box bounds of shape ``(10,)``.
      shift: Shifted global optimum of shape ``(10,)``.
      base_fn: Unshifted objective function with global minimum 0 at origin.
    """

    family: str
    seed: int
    lower: npt.NDArray[np.float64]
    upper: npt.NDArray[np.float64]
    shift: npt.NDArray[np.float64]
    base_fn: Callable[[npt.NDArray[np.float64]], float]


def _rastrigin(delta: npt.NDArray[np.float64]) -> float:
    """Evaluates the 10D Rastrigin function (minimum 0 at origin)."""
    return float(
        10.0 * delta.size
        + np.sum(delta * delta - 10.0 * np.cos(2.0 * math.pi * delta))
    )


def _ackley(delta: npt.NDArray[np.float64]) -> float:
    """Evaluates the 10D Ackley function (minimum 0 at origin)."""
    mean_sq = float(np.mean(delta * delta))
    mean_cos = float(np.mean(np.cos(2.0 * math.pi * delta)))
    val = (
        -20.0 * math.exp(-0.2 * math.sqrt(mean_sq))
        - math.exp(mean_cos)
        + 20.0
        + math.e
    )
    return max(0.0, float(val))


def _rosenbrock(delta: npt.NDArray[np.float64]) -> float:
    """Evaluates the 10D Rosenbrock function shifted to have minimum 0 at 0."""
    shifted = delta + 1.0
    left = shifted[:-1]
    right = shifted[1:]
    return float(np.sum(100.0 * (right - left * left) ** 2 + (1.0 - left) ** 2))


def _griewank(delta: npt.NDArray[np.float64]) -> float:
    """Evaluates the 10D Griewank function (minimum 0 at origin)."""
    indices = np.sqrt(np.arange(1, delta.size + 1, dtype=np.float64))
    sum_term = float(np.sum(delta * delta)) / 4000.0
    prod_term = float(np.prod(np.cos(delta / indices)))
    return max(0.0, sum_term - prod_term + 1.0)


def _build_problems() -> list[_BenchmarkProblem]:
    """Constructs the deterministic shifted 10D benchmark suite."""
    rng = np.random.default_rng(20261127)
    specs: tuple[
        tuple[str, float, float, Callable[[npt.NDArray[np.float64]], float]],
        ...,
    ] = (
        ("rastrigin", -5.12, 5.12, _rastrigin),
        ("ackley", -32.768, 32.768, _ackley),
        ("rosenbrock", -5.0, 10.0, _rosenbrock),
        ("griewank", -600.0, 600.0, _griewank),
    )
    problems: list[_BenchmarkProblem] = []
    for fam_idx, (family, low_val, high_val, func) in enumerate(specs):
        lower = np.full(DIMENSIONS, low_val, dtype=np.float64)
        upper = np.full(DIMENSIONS, high_val, dtype=np.float64)
        span = upper - lower
        for trial in range(SEEDS_PER_FUNCTION):
            shift = rng.uniform(lower + 0.2 * span, upper - 0.2 * span)
            problems.append(
                _BenchmarkProblem(
                    family=family,
                    seed=1000 + fam_idx * 100 + trial,
                    lower=lower,
                    upper=upper,
                    shift=shift,
                    base_fn=func,
                )
            )
    return problems


class _BudgetedObjective:
    """Wraps an objective function to enforce budget, bounds, and telemetry."""

    def __init__(self, problem: _BenchmarkProblem, budget: int) -> None:
        """Initializes the budgeted objective wrapper.

        Args:
          problem: Shifted benchmark problem definition.
          budget: Strict maximum number of allowed evaluations.
        """
        self._problem = problem
        self._budget = budget
        self.eval_count = 0
        self.best_value = float("inf")
        self._span = problem.upper - problem.lower
        self._sum_norm = np.zeros(DIMENSIONS, dtype=np.float64)
        self._sum_sq_norm = np.zeros(DIMENSIONS, dtype=np.float64)

    def __call__(self, point: npt.NDArray[np.float64]) -> float:
        """Evaluates the shifted objective at ``point`` within the budget."""
        if self.eval_count >= self._budget:
            raise RuntimeError(
                f"Exceeded evaluation budget of {self._budget} on "
                f"{self._problem.family}."
            )
        vector = np.asarray(point, dtype=np.float64)
        if vector.shape != (DIMENSIONS,):
            raise ValueError(
                f"Expected point of shape ({DIMENSIONS},), got {vector.shape}."
            )
        if not np.all(np.isfinite(vector)):
            raise ValueError("Candidate point contains NaN or Inf.")
        if np.any(vector < self._problem.lower - BOUNDS_TOLERANCE) or np.any(
            vector > self._problem.upper + BOUNDS_TOLERANCE
        ):
            raise ValueError(
                f"Candidate point out of bounds on {self._problem.family}."
            )
        clipped = np.clip(vector, self._problem.lower, self._problem.upper)
        value = float(self._problem.base_fn(clipped - self._problem.shift))
        self.eval_count += 1
        if value < self.best_value:
            self.best_value = value
        normed = (clipped - self._problem.lower) / self._span
        self._sum_norm += normed
        self._sum_sq_norm += normed * normed
        return value

    def exploration_spread(self) -> float:
        """Mean normalized standard deviation of evaluated points."""
        if self.eval_count <= 1:
            return 0.0
        mean = self._sum_norm / self.eval_count
        variance = np.maximum(
            0.0, self._sum_sq_norm / self.eval_count - mean * mean
        )
        return float(np.mean(np.sqrt(variance)))


def _load_optimize(program_path: pathlib.Path) -> Any:
    """Dynamically imports ``optimize`` from a candidate file."""
    spec = importlib.util.spec_from_file_location(
        "candidate_multimodal_opt",
        program_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec for {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    optimize_fn = getattr(module, "optimize", None)
    if not callable(optimize_fn):
        raise RuntimeError(
            "Candidate program must define callable optimize("
            "objective, bounds, budget, seed)."
        )
    return optimize_fn


def _failure_result(diagnostics: str, error: str) -> dict[str, Any]:
    """Constructs a standardized failing evaluation dictionary."""
    return {
        "passed": False,
        "score": float("-inf"),
        "metrics": {},
        "features": {},
        "diagnostics": diagnostics,
        "error": error,
    }


def _evaluate_problem(
    optimize_fn: Any,
    problem: _BenchmarkProblem,
) -> tuple[float, float, float]:
    """Runs ``optimize_fn`` on one problem and verifies the returned point."""
    wrapped = _BudgetedObjective(problem, EVAL_BUDGET)
    best_point, _ = optimize_fn(
        wrapped,
        (problem.lower.copy(), problem.upper.copy()),
        EVAL_BUDGET,
        problem.seed,
    )
    if wrapped.eval_count == 0:
        raise RuntimeError("Optimizer performed zero objective evaluations.")
    vector = np.asarray(best_point, dtype=np.float64)
    if vector.shape != (DIMENSIONS,) or not np.all(np.isfinite(vector)):
        raise ValueError("Returned best_point has invalid shape or non-finite.")
    if np.any(vector < problem.lower - BOUNDS_TOLERANCE) or np.any(
        vector > problem.upper + BOUNDS_TOLERANCE
    ):
        raise ValueError("Returned best_point violates box bounds.")
    clipped = np.clip(vector, problem.lower, problem.upper)
    verified = float(problem.base_fn(clipped - problem.shift))
    effective_best = max(verified, wrapped.best_value)
    return (
        effective_best,
        wrapped.eval_count / float(EVAL_BUDGET),
        wrapped.exploration_spread(),
    )


def evaluate(program_path: str) -> dict[str, Any]:
    """Evaluates a black-box optimizer on 10D shifted multimodal benchmarks.

    Args:
      program_path: Filesystem path to the candidate Python script.

    Returns:
      Evaluation dictionary with ``passed``, higher-is-better ``score`` (mean
      ``-log10(best_val + 1e-6)`` across the 4 functions), ``metrics``,
      ``features``, ``diagnostics``, and ``error``.
    """
    start_time = time.perf_counter()
    try:
        optimize_fn = _load_optimize(pathlib.Path(program_path))
    except Exception as exc:  # noqa: BLE001 - isolates untrusted candidate load.
        return _failure_result(f"Failed to import candidate: {exc}", str(exc))

    family_raw: dict[str, list[float]] = {
        "rastrigin": [],
        "ackley": [],
        "rosenbrock": [],
        "griewank": [],
    }
    family_scores: dict[str, list[float]] = {key: [] for key in family_raw}
    utilizations: list[float] = []
    spreads: list[float] = []

    for problem in _build_problems():
        try:
            best_val, utilization, spread = _evaluate_problem(
                optimize_fn, problem
            )
        except Exception as exc:  # noqa: BLE001 - isolates candidate runtime.
            return _failure_result(
                f"Failed on {problem.family} (seed={problem.seed}): "
                f"{type(exc).__name__}: {exc}",
                f"{type(exc).__name__}: {exc}",
            )
        family_raw[problem.family].append(best_val)
        family_scores[problem.family].append(
            -math.log10(best_val + LOG_EPSILON)
        )
        utilizations.append(utilization)
        spreads.append(spread)

    elapsed_s = time.perf_counter() - start_time
    metrics: dict[str, float] = {
        f"{family}_neg_log10": float(np.mean(scores))
        for family, scores in family_scores.items()
    }
    mean_score = float(np.mean(list(metrics.values())))
    metrics["neg_runtime_s"] = -float(elapsed_s)

    bottleneck = min(
        family_scores, key=lambda fam: float(np.mean(family_scores[fam]))
    )
    summary_parts = [
        f"{fam}: mean_best={float(np.mean(family_raw[fam])):.3e} "
        f"(neg_log10={metrics[f'{fam}_neg_log10']:.3f})"
        for fam in family_raw
    ]
    diagnostics = (
        f"10D multimodal suite (budget={EVAL_BUDGET}/problem, "
        f"runtime={elapsed_s:.3f}s): "
        f"{'; '.join(summary_parts)}. "
        f"Overall score={mean_score:.4f}; bottleneck={bottleneck}."
    )
    return {
        "passed": True,
        "score": mean_score,
        "metrics": metrics,
        "features": {
            "budget_utilization": float(np.mean(utilizations)),
            "exploration_spread": float(np.mean(spreads)),
        },
        "diagnostics": diagnostics,
        "error": None,
    }
