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

"""Seed Mixture-of-Experts (MoE) expert replica placement algorithm."""

import numpy as np
import numpy.typing as npt


# EVOLVE-BLOCK-START
def place_experts(
    loads: npt.NDArray[np.float64],
    num_gpus: int,
    num_replicas_per_gpu: int,
) -> npt.NDArray[np.int64]:
    """Assigns logical MoE experts to physical GPU replica slots per layer.

    Each layer must cover every logical expert at least once. Extra slots beyond
    ``num_logical_experts`` provide redundant replicas whose load is split
    equally across all replicas of that logical expert.

    Args:
      loads: Positive token routing loads of shape
        ``(num_layers, num_logical_experts)``.
      num_gpus: Number of GPUs participating in expert parallelism.
      num_replicas_per_gpu: Number of physical expert slots per GPU.

    Returns:
      Integer placement array of shape
      ``(num_layers, num_gpus, num_replicas_per_gpu)`` containing logical
      expert indices in ``[0, num_logical_experts)``.
    """
    num_layers, num_experts = loads.shape
    total_slots = num_gpus * num_replicas_per_gpu
    placement = np.empty(
        (num_layers, num_gpus, num_replicas_per_gpu),
        dtype=np.int64,
    )

    for layer_idx in range(num_layers):
        flat_assignment = np.arange(total_slots, dtype=np.int64) % num_experts
        placement[layer_idx] = flat_assignment.reshape(
            num_gpus, num_replicas_per_gpu
        )

    return placement


# EVOLVE-BLOCK-END
