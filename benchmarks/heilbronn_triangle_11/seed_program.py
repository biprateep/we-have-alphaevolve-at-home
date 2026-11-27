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
# (maths/heilbronn_triangle/) for fast deterministic local-alphaevolve runs.

"""Seed search program for the 11-point Heilbronn triangle problem.

Points are represented in barycentric coordinates ``(u, v)`` inside the
standard simplex ``u >= 0``, ``v >= 0``, ``1 - u - v >= 0``. Because triangle
area ratios are affine-invariant, the minimum triangle area inside a unit-area
equilateral triangle equals ``min_{i < j < k} |det([p_i - p_k, p_j - p_k])|``.
"""

import itertools
import time

import numpy as np
import numpy.typing as npt

NUM_POINTS = 11
_TRIPLE_ARRAY = np.array(
    list(itertools.combinations(range(NUM_POINTS), 3)),
    dtype=np.int64,
)


def compute_triangle_areas(
    coordinates: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Computes normalized areas for all 165 triples of 11 barycentric points.

    Args:
        coordinates: Barycentric coordinates of shape ``(11, 2)``.

    Returns:
        Non-negative area ratios of shape ``(165,)`` relative to the outer
        triangle.
    """
    p0 = coordinates[_TRIPLE_ARRAY[:, 0]]
    p1 = coordinates[_TRIPLE_ARRAY[:, 1]]
    p2 = coordinates[_TRIPLE_ARRAY[:, 2]]
    return np.abs(
        (p0[:, 0] - p2[:, 0]) * (p1[:, 1] - p2[:, 1])
        - (p0[:, 1] - p2[:, 1]) * (p1[:, 0] - p2[:, 0])
    )


def min_area_triangle_ratio(coordinates: npt.NDArray[np.float64]) -> float:
    """Returns the minimum normalized triangle area for 11 simplex points.

    Args:
        coordinates: Barycentric coordinates of shape ``(11, 2)`` with
            ``u >= 0``, ``v >= 0``, and ``u + v <= 1``.

    Returns:
        Minimum triangle area ratio, or ``0.0`` if any point is invalid.
    """
    coords = np.asarray(coordinates, dtype=np.float64)
    if coords.shape != (NUM_POINTS, 2) or not np.isfinite(coords).all():
        return 0.0
    u_coord = coords[:, 0]
    v_coord = coords[:, 1]
    w_coord = 1.0 - u_coord - v_coord
    if (u_coord < 0.0).any() or (v_coord < 0.0).any() or (w_coord < 0.0).any():
        return 0.0
    return float(np.min(compute_triangle_areas(coords)))


def _project_to_simplex(
    point: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Projects a 2D point ``(u, v)`` onto ``u >= 0, v >= 0, u + v <= 1``."""
    u_val = max(0.0, float(point[0]))
    v_val = max(0.0, float(point[1]))
    total = u_val + v_val
    if total > 1.0:
        u_val /= total
        v_val /= total
    return np.array([u_val, v_val], dtype=np.float64)


# EVOLVE-BLOCK-START
def _propose_candidate(
    points: npt.NDArray[np.float64],
    rng: np.random.Generator,
    step_fraction: float,
) -> npt.NDArray[np.float64]:
    """Proposes a new candidate point configuration inside the simplex.

    Args:
        points: Current barycentric coordinates of shape ``(11, 2)``.
        rng: Seeded NumPy random generator.
        step_fraction: Search progress in ``[0.0, 1.0]``.

    Returns:
        Proposed barycentric coordinates of shape ``(11, 2)``.
    """
    del step_fraction  # Unused in uniform-resampling baseline.
    proposal = points.copy()
    cuts = np.sort(rng.random(2))
    new_point = np.array([cuts[0], cuts[1] - cuts[0]], dtype=np.float64)
    proposal[int(rng.integers(0, points.shape[0]))] = new_point
    return proposal


def _polish_solution(
    points: npt.NDArray[np.float64],
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Optionally refines the best configuration found by the main search.

    Args:
        points: Best barycentric coordinates found so far, shape ``(11, 2)``.
        rng: Seeded NumPy random generator.

    Returns:
        Refined barycentric coordinates of shape ``(11, 2)``.
    """
    del rng  # Unused in baseline.
    return points


def search_for_best_point_configuration(
    init_points: npt.NDArray[np.float64],
    seed: int = 0,
) -> npt.NDArray[np.float64]:
    """Searches for 11 points maximizing minimum triangle area in the simplex.

    Args:
        init_points: Initial barycentric coordinates of shape ``(11, 2)``.
        seed: Deterministic seed for the inner search generator.

    Returns:
        Best barycentric coordinates of shape ``(11, 2)`` discovered within
        the step and wall-clock budget.
    """
    rng = np.random.default_rng(seed)
    current = np.asarray(init_points, dtype=np.float64).copy()
    best = current.copy()
    best_score = min_area_triangle_ratio(best)

    max_steps = 300
    time_budget_s = 0.45
    start_time = time.perf_counter()

    for step in range(max_steps):
        if time.perf_counter() - start_time >= time_budget_s:
            break
        proposal = _propose_candidate(current, rng, step / max(1, max_steps))
        score = min_area_triangle_ratio(proposal)
        if score > best_score:
            best_score = score
            best = proposal.copy()
            current = proposal
        elif rng.random() < 0.5:
            current = best.copy()

    polished = _polish_solution(best, rng)
    if min_area_triangle_ratio(polished) > best_score:
        best = polished
    return best


# EVOLVE-BLOCK-END
