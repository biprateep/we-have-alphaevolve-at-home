# Copyright 2026 local-alphaevolve contributors
# Adapted in part from Google DeepMind's AlphaEvolve
# (Copyright 2026 Google LLC).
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

"""Seed program for the First Autocorrelation Inequality (C1) benchmark."""

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def sequence_score(sequence: FloatArray) -> float:
    """Computes the negated C1 upper bound for a non-negative step function.

    Args:
      sequence: 1D array of non-negative step heights with length at least 500.

    Returns:
      ``-2 * n * max(convolve(f, f)) / sum(f)**2`` (higher is better), or
      ``-inf`` if constraints are violated.
    """
    num_steps = len(sequence)
    if num_steps < 500 or not np.isfinite(sequence).all():
        return float("-inf")
    clipped = np.clip(sequence, 0.0, 10.0)
    total = float(np.sum(clipped))
    if total * total < 0.01:
        return float("-inf")
    peak_conv = float(np.max(np.convolve(clipped, clipped)))
    return -2.0 * num_steps * peak_conv / (total * total)


# EVOLVE-BLOCK-START
def construct_step_function() -> FloatArray:
    """Constructs a non-negative step function minimizing the C1 bound.

    Returns:
      1D float64 array of non-negative step heights of length at least 500.
    """
    num_steps = 600
    sequence = np.ones(num_steps, dtype=np.float64)
    return sequence


# EVOLVE-BLOCK-END
