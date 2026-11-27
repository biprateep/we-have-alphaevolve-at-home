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
# Adapted from Google DeepMind's alphaevolve circle packing benchmark
# (maths/circle_packing/) for local-alphaevolve (n=26 circles in unit square).

"""Strict evaluator for packing 26 disjoint circles inside the unit square."""

import importlib.util
import math
import pathlib
import time
from typing import Any

import numpy as np
import numpy.typing as npt

NUM_CIRCLES = 26
GEOMETRY_TOLERANCE = 1e-9
SOTA_SUM_OF_RADII = 2.63586275
THEORETICAL_UPPER_BOUND = math.sqrt(NUM_CIRCLES / math.pi)


def _load_constructor(program_path: pathlib.Path) -> Any:
    """Dynamically imports ``construct_packing`` from a candidate script."""
    spec = importlib.util.spec_from_file_location(
        "candidate_circle_packing_26",
        program_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    constructor = getattr(module, "construct_packing", None)
    if not callable(constructor):
        raise RuntimeError(
            "Candidate must define callable construct_packing(num_circles)."
        )
    return constructor


def _check_array_shapes(
    centers: npt.NDArray[np.float64],
    radii: npt.NDArray[np.float64],
) -> str | None:
    """Validates array shapes, finiteness, and non-negative radii."""
    if centers.shape != (NUM_CIRCLES, 2):
        return (
            f"Expected centers shape ({NUM_CIRCLES}, 2), got {centers.shape}."
        )
    if radii.shape != (NUM_CIRCLES,):
        return f"Expected radii shape ({NUM_CIRCLES},), got {radii.shape}."
    if not np.isfinite(centers).all() or not np.isfinite(radii).all():
        return "Non-finite values in centers or radii."
    if (radii < 0.0).any():
        bad = int(np.argmin(radii))
        return f"Negative radius at circle {bad}: r={float(radii[bad]):.6f}."
    return None


def _check_walls(
    centers: npt.NDArray[np.float64],
    radii: npt.NDArray[np.float64],
) -> tuple[str | None, float, int]:
    """Validates unit-square boundary containment for all circles."""
    wall_slacks = (
        np.minimum(
            np.minimum(centers[:, 0], 1.0 - centers[:, 0]),
            np.minimum(centers[:, 1], 1.0 - centers[:, 1]),
        )
        - radii
    )
    worst_idx = int(np.argmin(wall_slacks))
    min_wall_gap = float(wall_slacks[worst_idx])
    if min_wall_gap < -GEOMETRY_TOLERANCE:
        cx, cy = float(centers[worst_idx, 0]), float(centers[worst_idx, 1])
        rad = float(radii[worst_idx])
        return (
            f"Boundary violation for circle {worst_idx}: "
            f"center=({cx:.5f}, {cy:.5f}), r={rad:.5f}, "
            f"violation={-min_wall_gap:.3e}.",
            min_wall_gap,
            worst_idx,
        )
    return None, min_wall_gap, worst_idx


def _check_pairwise_overlap(
    centers: npt.NDArray[np.float64],
    radii: npt.NDArray[np.float64],
) -> tuple[str | None, float, tuple[int, int]]:
    """Checks pairwise non-overlap and identifies the tightest circle pair."""
    diff = centers[:, None, :] - centers[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    idx_i, idx_j = np.triu_indices(NUM_CIRCLES, k=1)
    gaps = dists[idx_i, idx_j] - (radii[idx_i] + radii[idx_j])
    worst_pos = int(np.argmin(gaps))
    min_gap = float(gaps[worst_pos])
    pair = (int(idx_i[worst_pos]), int(idx_j[worst_pos]))
    if min_gap < -GEOMETRY_TOLERANCE:
        ci, cj = pair
        dist_val = float(dists[ci, cj])
        r_sum = float(radii[ci] + radii[cj])
        return (
            f"Overlap violation between circles ({ci}, {cj}): "
            f"dist={dist_val:.6f}, r_i+r_j={r_sum:.6f}, "
            f"overlap={-min_gap:.3e}.",
            min_gap,
            pair,
        )
    return None, min_gap, pair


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


def _summarize_valid_packing(
    radii: npt.NDArray[np.float64],
    min_pair_gap: float,
    tight_pair: tuple[int, int],
    min_wall_gap: float,
    wall_idx: int,
    elapsed_s: float,
) -> dict[str, Any]:
    """Formats metrics, MAP-Elites features, and diagnostics for valid input."""
    sum_of_radii = float(np.sum(radii))
    area_coverage = float(np.sum(np.pi * np.square(radii)))
    min_radius = float(np.min(radii))
    max_radius = float(np.max(radii))
    radius_std = float(np.std(radii))
    gap_to_sota = SOTA_SUM_OF_RADII - sum_of_radii
    diagnostics = (
        f"Valid 26-circle packing: sum_of_radii={sum_of_radii:.6f} "
        f"(gap_to_sota={gap_to_sota:.6f} vs AE SOTA {SOTA_SUM_OF_RADII:.6f}), "
        f"area_coverage={area_coverage:.4f}, min_r={min_radius:.4f}, "
        f"max_r={max_radius:.4f}, radius_std={radius_std:.4f}, "
        f"tightest_pair={tight_pair} (gap={min_pair_gap:.2e}), "
        f"tightest_wall_circle={wall_idx} (gap={min_wall_gap:.2e})."
    )
    return {
        "passed": True,
        "score": sum_of_radii,
        "metrics": {
            "sum_of_radii": sum_of_radii,
            "area_coverage": area_coverage,
            "min_radius": min_radius,
            "neg_gap_to_sota": -gap_to_sota,
            "neg_runtime_s": -elapsed_s,
        },
        "features": {
            "radius_std": radius_std,
            "area_coverage": area_coverage,
        },
        "diagnostics": diagnostics,
        "error": None,
    }


def evaluate(program_path: str) -> dict[str, Any]:
    """Evaluates a candidate 26-circle unit-square packing program.

    Args:
        program_path: Filesystem path to the candidate Python module.

    Returns:
        Evaluation dictionary with ``passed``, ``score`` (``sum_of_radii``),
        higher-is-better ``metrics``, MAP-Elites ``features``, ``diagnostics``,
        and ``error``.
    """
    start_time = time.perf_counter()
    try:
        constructor = _load_constructor(pathlib.Path(program_path))
        result = constructor(NUM_CIRCLES)
    except Exception as exc:  # noqa: BLE001 - isolates untrusted candidate code.
        elapsed_s = time.perf_counter() - start_time
        return _failure(
            f"Candidate execution failed: {type(exc).__name__}: {exc}",
            elapsed_s,
        )

    elapsed_s = time.perf_counter() - start_time
    if not isinstance(result, tuple) or len(result) not in (2, 3):
        return _failure(
            "construct_packing must return (centers, radii, sum_of_radii) or "
            "(centers, radii).",
            elapsed_s,
        )

    centers = np.asarray(result[0], dtype=np.float64)
    radii = np.asarray(result[1], dtype=np.float64)
    shape_err = _check_array_shapes(centers, radii)
    if shape_err is not None:
        return _failure(shape_err, elapsed_s)
    wall_err, min_wall_gap, wall_idx = _check_walls(centers, radii)
    if wall_err is not None:
        return _failure(wall_err, elapsed_s)
    pair_err, min_pair_gap, tight_pair = _check_pairwise_overlap(centers, radii)
    if pair_err is not None:
        return _failure(pair_err, elapsed_s)
    if float(np.sum(radii)) > THEORETICAL_UPPER_BOUND + 1e-6:
        return _failure(
            "Impossible sum_of_radii exceeds upper bound.", elapsed_s
        )
    return _summarize_valid_packing(
        radii, min_pair_gap, tight_pair, min_wall_gap, wall_idx, elapsed_s
    )
