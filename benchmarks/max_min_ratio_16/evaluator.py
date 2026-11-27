# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Adapted from Google DeepMind's alphaevolve max/min distance ratio benchmark
# (maths/max_min_ratio/) for pure-NumPy local-alphaevolve evaluation.

"""Pure-NumPy evaluator for the 16-point 2D max/min distance ratio problem."""

import importlib.util
import inspect
import math
import pathlib
import time
from typing import Any

import numpy as np
import numpy.typing as npt

NUM_POINTS = 16
DIMENSION = 2
MIN_SQ_DISTANCE_EPS = 1e-12
SOTA_NEG_RATIO_SQ = -12.88927


def _load_constructor(program_path: pathlib.Path) -> Any:
    """Loads ``construct_point_set`` from a candidate script."""
    spec = importlib.util.spec_from_file_location(
        "candidate_max_min_ratio_16",
        program_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    constructor = getattr(module, "construct_point_set", None)
    if not callable(constructor):
        raise RuntimeError(
            "Candidate must define callable construct_point_set(num_points)."
        )
    return constructor


def _invoke_constructor(constructor: Any) -> npt.NDArray[np.float64]:
    """Calls candidate constructor with ``NUM_POINTS`` when accepted."""
    params = inspect.signature(constructor).parameters
    raw = constructor(NUM_POINTS) if params else constructor()
    return np.asarray(raw, dtype=np.float64)


def _failure(message: str, elapsed_s: float) -> dict[str, Any]:
    """Builds a standardized failure dictionary."""
    return {
        "passed": False,
        "score": float("-inf"),
        "metrics": {"neg_runtime_s": -elapsed_s},
        "features": {},
        "diagnostics": message,
        "error": message,
    }


def _build_valid_result(
    clipped: npt.NDArray[np.float64],
    pair_sq: npt.NDArray[np.float64],
    min_pair: tuple[int, int],
    max_pair: tuple[int, int],
    elapsed_s: float,
) -> dict[str, Any]:
    """Formats metrics, MAP-Elites features, and diagnostics for valid input."""
    min_sq = float(np.min(pair_sq))
    max_sq = float(np.max(pair_sq))
    score = -max_sq / min_sq
    ratio = math.sqrt(-score)
    gap_to_sota = SOTA_NEG_RATIO_SQ - score
    centroid = np.mean(clipped, axis=0)
    radii = np.linalg.norm(clipped - centroid, axis=1)
    radius_cv = float(np.std(radii) / max(float(np.mean(radii)), 1e-12))
    min_dist = math.sqrt(min_sq)
    max_dist = math.sqrt(max_sq)
    close_pair_frac = float(np.mean(np.sqrt(pair_sq) <= 1.15 * min_dist))
    diagnostics = (
        f"Valid 16-point 2D set: score=-(d_max/d_min)^2={score:.6f} "
        f"(d_max/d_min={ratio:.6f}, gap_to_sota={gap_to_sota:.6f} vs "
        f"AE SOTA {SOTA_NEG_RATIO_SQ:.5f}), "
        f"closest_pair={min_pair} (d_min={min_dist:.5f}), "
        f"furthest_pair={max_pair} (d_max={max_dist:.5f}), "
        f"close_pair_frac={close_pair_frac:.3f}."
    )
    return {
        "passed": True,
        "score": score,
        "metrics": {
            "neg_ratio_sq": score,
            "neg_ratio": -ratio,
            "neg_gap_to_sota": -gap_to_sota,
            "neg_runtime_s": -elapsed_s,
        },
        "features": {
            "radius_cv": radius_cv,
            "close_pair_frac": close_pair_frac,
        },
        "diagnostics": diagnostics,
        "error": None,
    }


def _analyze_points(
    points: npt.NDArray[np.float64],
    elapsed_s: float,
) -> dict[str, Any]:
    """Validates 16 points and computes exact ratio, metrics, and features."""
    if points.shape != (NUM_POINTS, DIMENSION):
        return _failure(
            f"Expected shape ({NUM_POINTS}, {DIMENSION}), got {points.shape}.",
            elapsed_s,
        )
    if not np.isfinite(points).all():
        return _failure("Non-finite coordinates detected.", elapsed_s)

    clipped = np.clip(points, -1000.0, 1000.0)
    diff = clipped[:, None, :] - clipped[None, :, :]
    sq_dists = np.sum(diff * diff, axis=-1)
    idx_i, idx_j = np.triu_indices(NUM_POINTS, k=1)
    pair_sq = sq_dists[idx_i, idx_j]

    min_pos = int(np.argmin(pair_sq))
    max_pos = int(np.argmax(pair_sq))
    min_sq = float(pair_sq[min_pos])
    max_sq = float(pair_sq[max_pos])
    min_pair = (int(idx_i[min_pos]), int(idx_j[min_pos]))
    max_pair = (int(idx_i[max_pos]), int(idx_j[max_pos]))

    if min_sq < MIN_SQ_DISTANCE_EPS:
        return _failure(
            f"Coincident points at pair {min_pair}: min_sq_dist={min_sq:.3e}.",
            elapsed_s,
        )
    if -max_sq / min_sq > -1.0:
        return _failure("Impossible score > -1.0.", elapsed_s)
    return _build_valid_result(clipped, pair_sq, min_pair, max_pair, elapsed_s)


def evaluate(program_path: str) -> dict[str, Any]:
    """Evaluates a candidate 16-point 2D max/min distance ratio constructor.

    Args:
        program_path: Filesystem path to the candidate Python script.

    Returns:
        Evaluation dictionary with ``passed``, ``score`` (``-(d_max/d_min)^2``),
        higher-is-better ``metrics``, MAP-Elites ``features``, ``diagnostics``,
        and ``error``.
    """
    start_time = time.perf_counter()
    try:
        constructor = _load_constructor(pathlib.Path(program_path))
        points = _invoke_constructor(constructor)
    except Exception as exc:  # noqa: BLE001 - isolates untrusted candidate code.
        elapsed_s = time.perf_counter() - start_time
        return _failure(
            f"Candidate execution failed: {type(exc).__name__}: {exc}",
            elapsed_s,
        )
    elapsed_s = time.perf_counter() - start_time
    return _analyze_points(points, elapsed_s)
