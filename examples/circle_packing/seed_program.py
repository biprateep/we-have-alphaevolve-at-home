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
# Adapted from Google DeepMind's alphaevolve circle packing seed program for
# local-alphaevolve (n=16 circles in the unit square).
"""Constructor-based circle packing seed for 16 circles in a unit square."""

import numpy as np
import numpy.typing as npt


# EVOLVE-BLOCK-START
def construct_packing(
    num_circles: int = 16,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    """Constructs a valid arrangement of circles inside the unit square.

    Maximizes the sum of circle radii subject to non-overlap and unit-square
    containment constraints.

    Args:
        num_circles: Number of circles to place inside ``[0, 1] x [0, 1]``.

    Returns:
        Tuple ``(centers, radii, sum_of_radii)`` where ``centers`` has shape
        ``(num_circles, 2)``, ``radii`` has shape ``(num_circles,)``, and
        ``sum_of_radii`` is the total radius sum.
    """
    centers = np.zeros((num_circles, 2), dtype=np.float64)
    if num_circles >= 1:
        centers[0] = [0.5, 0.5]

    inner_count = min(5, max(0, num_circles - 1))
    for index in range(inner_count):
        angle = 2.0 * np.pi * index / inner_count
        centers[index + 1] = [
            0.5 + 0.24 * np.cos(angle),
            0.5 + 0.24 * np.sin(angle),
        ]

    outer_start = 1 + inner_count
    outer_count = max(0, num_circles - outer_start)
    for index in range(outer_count):
        angle = 2.0 * np.pi * index / max(1, outer_count)
        centers[outer_start + index] = [
            0.5 + 0.43 * np.cos(angle),
            0.5 + 0.43 * np.sin(angle),
        ]

    centers = np.clip(centers, 0.02, 0.98)
    radii = compute_max_radii(centers)
    sum_radii = float(np.sum(radii))
    return centers, radii, sum_radii


def compute_max_radii(
    centers: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Computes valid non-overlapping radii for fixed circle centers.

    Args:
        centers: Circle center coordinates of shape ``(num_circles, 2)`` inside
            ``[0, 1] x [0, 1]``.

    Returns:
        Valid radii array of shape ``(num_circles,)`` satisfying border and
        pairwise non-overlap constraints.
    """
    count = centers.shape[0]
    radii = np.ones(count, dtype=np.float64)

    for i in range(count):
        x_coord, y_coord = float(centers[i, 0]), float(centers[i, 1])
        radii[i] = min(x_coord, y_coord, 1.0 - x_coord, 1.0 - y_coord)

    for i in range(count):
        for j in range(i + 1, count):
            dist = float(np.linalg.norm(centers[i] - centers[j]))
            if radii[i] + radii[j] > dist:
                scale = dist / (radii[i] + radii[j] + 1e-9)
                radii[i] *= scale
                radii[j] *= scale

    return np.maximum(radii, 0.0)


# EVOLVE-BLOCK-END
