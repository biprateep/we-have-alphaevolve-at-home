# Copyright 2026 local-alphaevolve contributors
# SPDX-License-Identifier: Apache-2.0

"""Seed program for the FunSearch Cap Set in F_3^8 benchmark."""

import numpy as np
import numpy.typing as npt

IntArray = npt.NDArray[np.int32]
FloatArray = npt.NDArray[np.float64]


# EVOLVE-BLOCK-START
def priority(vectors: IntArray) -> FloatArray:
    """Assigns greedy selection priorities to all 3^8 vectors in F_3^8.

    Higher-priority vectors are considered earlier by the evaluator's greedy
    line-free elimination loop.

    Args:
      vectors: Integer array of shape ``(6561, 8)`` with entries in
        ``{0, 1, 2}``.

    Returns:
      1D float64 array of shape ``(6561,)`` giving a finite priority score for
      each vector.
    """
    zero_counts = (vectors == 0).sum(axis=1)
    return zero_counts.astype(np.float64)


# EVOLVE-BLOCK-END
