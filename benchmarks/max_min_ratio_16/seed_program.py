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
# (maths/max_min_ratio/) for pure-NumPy local-alphaevolve evaluation (n=16, 2D).

"""Seed constructor for 16 points in R^2 minimizing (d_max / d_min)^2."""

import numpy as np
import numpy.typing as npt

NUM_POINTS = 16
DIMENSION = 2


def compute_negative_squared_ratio(
    points: npt.NDArray[np.float64],
) -> float:
    """Computes ``-(d_max / d_min)^2`` in pure NumPy.

    Args:
        points: Point coordinates of shape ``(16, 2)``.

    Returns:
        Negative squared max-to-min pairwise Euclidean distance ratio, or
        ``-inf`` if any two points coincide or inputs are non-finite.
    """
    arr = np.asarray(points, dtype=np.float64)
    if arr.shape != (NUM_POINTS, DIMENSION) or not np.isfinite(arr).all():
        return float("-inf")
    diff = arr[:, None, :] - arr[None, :, :]
    sq_dists = np.sum(diff * diff, axis=-1)
    idx_i, idx_j = np.triu_indices(NUM_POINTS, k=1)
    pair_sq = sq_dists[idx_i, idx_j]
    min_sq = float(np.min(pair_sq))
    if min_sq <= 1e-12:
        return float("-inf")
    return -float(np.max(pair_sq)) / min_sq


# EVOLVE-BLOCK-START
def _refine_points(
    points: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Refines an initial 16-point configuration to tighten ``d_max / d_min``.

    Args:
        points: Initial 2D coordinates of shape ``(16, 2)``.

    Returns:
        Refined 2D coordinates of shape ``(16, 2)``.
    """
    return points


def construct_point_set(
    num_points: int = 16,
) -> npt.NDArray[np.float64]:
    """Constructs 16 points in R^2 minimizing ``(d_max / d_min)^2``.

    Starts from a 4x4 square lattice achieving ``-(d_max / d_min)^2 = -18.0``.

    Args:
        num_points: Number of 2D points to generate (expected 16).

    Returns:
        Point array of shape ``(num_points, 2)``.
    """
    side = int(np.ceil(np.sqrt(num_points)))
    coords = np.linspace(-1.5, 1.5, side, dtype=np.float64)
    points = np.zeros((num_points, 2), dtype=np.float64)
    cursor = 0
    for y_val in coords:
        for x_val in coords:
            if cursor < num_points:
                points[cursor] = [float(x_val), float(y_val)]
                cursor += 1
    return _refine_points(points)


# EVOLVE-BLOCK-END
