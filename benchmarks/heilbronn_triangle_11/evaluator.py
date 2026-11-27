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
# Adapted from Google DeepMind's alphaevolve Heilbronn triangle benchmark
# (maths/heilbronn_triangle/) for local-alphaevolve.

"""Exact evaluator for the 11-point Heilbronn triangle benchmark."""

import importlib.util
import inspect
import itertools
import pathlib
import time
from typing import Any

import numpy as np
import numpy.typing as npt

NUM_POINTS = 11
EVAL_SEEDS = (101, 202, 303)
SIMPLEX_TOLERANCE = 1e-12
SOTA_MIN_AREA = 0.0365
_TRIPLE_INDICES = np.array(
    list(itertools.combinations(range(NUM_POINTS), 3)),
    dtype=np.int64,
)


def _sample_initial_simplex_points(seed: int) -> npt.NDArray[np.float64]:
    """Samples 11 deterministic uniform barycentric points in the simplex."""
    rng = np.random.default_rng(seed)
    cuts = np.sort(rng.random((NUM_POINTS, 2)), axis=1)
    u_coords = cuts[:, 0]
    v_coords = cuts[:, 1] - cuts[:, 0]
    return np.column_stack((u_coords, v_coords)).astype(np.float64)


def _load_search_fn(program_path: pathlib.Path) -> Any:
    """Loads ``search_for_best_point_configuration`` from a candidate file."""
    spec = importlib.util.spec_from_file_location(
        "candidate_heilbronn_11",
        program_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    search_fn = getattr(module, "search_for_best_point_configuration", None)
    if not callable(search_fn):
        raise RuntimeError(
            "Candidate must define search_for_best_point_configuration."
        )
    return search_fn


def _invoke_search(
    search_fn: Any,
    init_points: npt.NDArray[np.float64],
    seed: int,
) -> npt.NDArray[np.float64]:
    """Calls candidate search function with optional deterministic ``seed``."""
    params = inspect.signature(search_fn).parameters
    if "seed" in params:
        raw = search_fn(init_points.copy(), seed=seed)
    else:
        raw = search_fn(init_points.copy())
    return np.asarray(raw, dtype=np.float64)


def _verify_point_set(
    coords: npt.NDArray[np.float64],
) -> tuple[str | None, npt.NDArray[np.float64]]:
    """Verifies simplex containment and computes all 165 triangle areas."""
    empty = np.empty(0, dtype=np.float64)
    if coords.shape != (NUM_POINTS, 2):
        return (
            f"Expected shape ({NUM_POINTS}, 2), got {coords.shape}.",
            empty,
        )
    if not np.isfinite(coords).all():
        return "Non-finite coordinates detected.", empty

    u_val = coords[:, 0]
    v_val = coords[:, 1]
    w_val = 1.0 - u_val - v_val
    min_bary = float(min(np.min(u_val), np.min(v_val), np.min(w_val)))
    if min_bary < -SIMPLEX_TOLERANCE:
        return (
            f"Point outside triangle simplex: min barycentric={min_bary:.3e}.",
            empty,
        )

    p0 = coords[_TRIPLE_INDICES[:, 0]]
    p1 = coords[_TRIPLE_INDICES[:, 1]]
    p2 = coords[_TRIPLE_INDICES[:, 2]]
    areas = np.abs(
        (p0[:, 0] - p2[:, 0]) * (p1[:, 1] - p2[:, 1])
        - (p0[:, 1] - p2[:, 1]) * (p1[:, 0] - p2[:, 0])
    )
    if float(np.max(areas)) > 1.0 + 1e-9:
        return "Invalid triangle area > 1.0.", empty
    return None, areas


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


def _summarize_valid_run(
    best_coords: npt.NDArray[np.float64],
    best_areas: npt.NDArray[np.float64],
    seed_scores: list[float],
    elapsed_s: float,
) -> dict[str, Any]:
    """Formats metrics, MAP-Elites features, and diagnostics for a valid run."""
    worst_idx = int(np.argmin(best_areas))
    min_area = float(best_areas[worst_idx])
    mean_seed_score = float(np.mean(seed_scores))
    median_area = float(np.median(best_areas))
    worst_triple = tuple(int(v) for v in _TRIPLE_INDICES[worst_idx])

    bary_min = np.minimum(
        np.minimum(best_coords[:, 0], best_coords[:, 1]),
        1.0 - best_coords[:, 0] - best_coords[:, 1],
    )
    boundary_fraction = float(np.mean(bary_min < 0.03))
    area_cv = float(np.std(best_areas) / max(float(np.mean(best_areas)), 1e-12))
    gap_to_sota = SOTA_MIN_AREA - min_area

    diagnostics = (
        f"Valid 11-point Heilbronn configuration: best_min_area={min_area:.6f} "
        f"(gap_to_sota={gap_to_sota:.6f} vs AE SOTA {SOTA_MIN_AREA:.4f}), "
        f"mean_3seed_area={mean_seed_score:.6f}, "
        f"median_triple_area={median_area:.5f}, "
        f"worst_triple={worst_triple}, "
        f"boundary_fraction={boundary_fraction:.2f}."
    )
    return {
        "passed": True,
        "score": min_area,
        "metrics": {
            "min_area": min_area,
            "mean_seed_min_area": mean_seed_score,
            "median_triple_area": median_area,
            "neg_gap_to_sota": -gap_to_sota,
            "neg_runtime_s": -elapsed_s,
        },
        "features": {
            "boundary_fraction": boundary_fraction,
            "area_cv": area_cv,
        },
        "diagnostics": diagnostics,
        "error": None,
    }


def _evaluate_seed(
    search_fn: Any,
    seed: int,
) -> tuple[str | None, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Runs and verifies candidate search for a single deterministic seed."""
    empty = np.empty(0, dtype=np.float64)
    init_points = _sample_initial_simplex_points(seed)
    try:
        coords = _invoke_search(search_fn, init_points, seed)
    except Exception as exc:  # noqa: BLE001 - isolates candidate runtime.
        return (
            f"Candidate failed on seed {seed}: {type(exc).__name__}: {exc}",
            empty,
            empty,
        )
    error, areas = _verify_point_set(coords)
    if error is not None:
        return f"Invalid configuration on seed {seed}: {error}", empty, empty
    return None, coords, areas


def evaluate(program_path: str) -> dict[str, Any]:
    """Evaluates a candidate Heilbronn 11-point search algorithm on 3 seeds.

    Args:
        program_path: Filesystem path to the candidate Python script.

    Returns:
        Evaluation dictionary with ``passed``, ``score`` (best minimum triangle
        area across 3 deterministic seeds), higher-is-better ``metrics``,
        MAP-Elites ``features``, ``diagnostics``, and ``error``.
    """
    start_time = time.perf_counter()
    try:
        search_fn = _load_search_fn(pathlib.Path(program_path))
    except Exception as exc:  # noqa: BLE001 - isolates untrusted candidate code.
        return _failure(
            f"Candidate import failed: {type(exc).__name__}: {exc}",
            time.perf_counter() - start_time,
        )

    best_score = float("-inf")
    best_coords: npt.NDArray[np.float64] | None = None
    best_areas: npt.NDArray[np.float64] | None = None
    seed_scores: list[float] = []

    for seed in EVAL_SEEDS:
        err, coords, areas = _evaluate_seed(search_fn, seed)
        if err is not None:
            return _failure(err, time.perf_counter() - start_time)
        min_area = float(np.min(areas))
        seed_scores.append(min_area)
        if min_area > best_score:
            best_score = min_area
            best_coords = coords
            best_areas = areas

    elapsed_s = time.perf_counter() - start_time
    if best_coords is None or best_areas is None:
        return _failure("No valid configurations produced.", elapsed_s)
    return _summarize_valid_run(best_coords, best_areas, seed_scores, elapsed_s)
