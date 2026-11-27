# Copyright 2026 local-alphaevolve contributors
# SPDX-License-Identifier: Apache-2.0

"""Seed program for the FunSearch Weibull Online Bin Packing benchmark."""

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


# EVOLVE-BLOCK-START
def priority(item_size: float, bins_remaining: FloatArray) -> FloatArray:
    """Scores each valid open bin for placing the current online item.

    All entries in ``bins_remaining`` satisfy ``bins_remaining >= item_size``.
    The evaluator places ``item_size`` into the bin with the highest returned
    score (opening a new capacity-100 bin automatically if no open bin fits).

    Args:
      item_size: Integer item size in ``[1, 100]`` as a float.
      bins_remaining: 1D float64 array of remaining capacities of valid open
        bins.

    Returns:
      1D float64 array of the same shape as ``bins_remaining`` giving a finite
      priority score for each candidate bin.
    """
    return bins_remaining - item_size


# EVOLVE-BLOCK-END
