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
# (maths/circle_packing/) for pure-NumPy local-alphaevolve evaluation (n=26).

"""Seed circle-packing constructor for 26 circles in the unit square."""

import numpy as np
import numpy.typing as npt


# EVOLVE-BLOCK-START
def construct_packing(
    num_circles: int = 26,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    """Constructs a valid packing of circles inside ``[0, 1] x [0, 1]``.

    Args:
        num_circles: Number of circles to place inside the unit square.

    Returns:
        Tuple ``(centers, radii, sum_of_radii)`` with ``centers`` of shape
        ``(num_circles, 2)``, ``radii`` of shape ``(num_circles,)``, and
        scalar ``sum_of_radii``.
    """
    centers = np.zeros((num_circles, 2), dtype=np.float64)
    if num_circles >= 1:
        centers[0] = [0.5, 0.5]

    inner_count = min(8, max(0, num_circles - 1))
    for index in range(inner_count):
        angle = 2.0 * np.pi * index / max(1, inner_count)
        centers[index + 1] = [
            0.5 + 0.22 * np.cos(angle),
            0.5 + 0.22 * np.sin(angle),
        ]

    outer_start = 1 + inner_count
    outer_count = max(0, num_circles - outer_start)
    for index in range(outer_count):
        angle = 2.0 * np.pi * index / max(1, outer_count)
        centers[outer_start + index] = [
            0.5 + 0.435 * np.cos(angle),
            0.5 + 0.435 * np.sin(angle),
        ]

    centers = np.clip(centers, 0.02, 0.98)
    radii = compute_max_radii(centers)
    return centers, radii, float(np.sum(radii))


def compute_max_radii(
    centers: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Computes valid non-overlapping radii for fixed circle centers.

    Args:
        centers: Circle centers of shape ``(num_circles, 2)`` in ``[0, 1]^2``.

    Returns:
        Valid radii array of shape ``(num_circles,)`` satisfying border and
        pairwise non-overlap constraints.
    """
    border_limits = np.minimum(
        np.minimum(centers[:, 0], 1.0 - centers[:, 0]),
        np.minimum(centers[:, 1], 1.0 - centers[:, 1]),
    )
    diff = centers[:, None, :] - centers[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dists, np.inf)
    nearest_half = 0.5 * np.min(dists, axis=1) - 1e-9
    radii = np.maximum(np.minimum(border_limits, nearest_half), 0.0)
    return radii


# EVOLVE-BLOCK-END
