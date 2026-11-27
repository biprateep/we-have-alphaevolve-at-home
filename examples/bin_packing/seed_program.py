# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 local-alphaevolve contributors.

"""Seed program for online 1D bin-packing heuristic evolution."""

from collections.abc import Sequence


# EVOLVE-BLOCK-START
def select_bin(
    item_size: float,
    bin_remaining: Sequence[float],
) -> int:
    """Selects a bin index for the next online item.

    Uses a baseline first-fit rule that chooses the earliest open bin able to
    fit ``item_size``, or returns ``-1`` to open a new unit-capacity bin.

    Args:
        item_size: Size of the incoming item in ``(0.0, 1.0]``.
        bin_remaining: Remaining capacity for each currently open bin.

    Returns:
        Zero-based index of the selected open bin, or ``-1`` to open a new bin.
    """
    tolerance = 1e-9
    for bin_index, remaining in enumerate(bin_remaining):
        if remaining + tolerance >= item_size:
            return bin_index
    return -1


# EVOLVE-BLOCK-END
