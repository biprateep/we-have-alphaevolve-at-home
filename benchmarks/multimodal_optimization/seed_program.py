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

"""Seed black-box optimizer for 10D multimodal function minimization."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt


# EVOLVE-BLOCK-START
def optimize(
    objective: Callable[[npt.NDArray[np.float64]], float],
    bounds: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    budget: int,
    seed: int,
) -> tuple[npt.NDArray[np.float64], float]:
    """Minimizes a black-box scalar objective within a fixed evaluation budget.

    Args:
      objective: Callable taking a 1D float64 array of shape ``(dim,)`` and
        returning a scalar objective value to minimize.
      bounds: Tuple ``(lower, upper)`` of 1D float64 arrays with shape
        ``(dim,)`` defining the box constraints.
      budget: Maximum number of calls permitted to ``objective``.
      seed: Deterministic integer random seed.

    Returns:
      Tuple ``(best_point, best_value)`` containing the best feasible vector
      and its objective value.
    """
    lower, upper = bounds
    rng = np.random.default_rng(seed)
    best_point = rng.uniform(lower, upper)
    best_value = float(objective(best_point))

    for _ in range(budget - 1):
        candidate = rng.uniform(lower, upper)
        value = float(objective(candidate))
        if value < best_value:
            best_value = value
            best_point = candidate.copy()

    return best_point, best_value


# EVOLVE-BLOCK-END
