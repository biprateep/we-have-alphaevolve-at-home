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

"""Seed PyTorch eager implementation of fused RMSNorm + Residual + SwiGLU.

Designed for evolutionary Triton kernel discovery targeting NVIDIA DGX Spark
GB10 (``sm_121``, 273 GB/s unified memory). Inside the evolve block you may
import ``torch``, ``triton``, and ``triton.language as tl`` when running with
``evaluator.python_bin`` pointed at a CUDA-enabled Python environment.
"""

import importlib
from typing import Any


# EVOLVE-BLOCK-START
def fused_rmsnorm_residual_swiglu(
    x: Any,  # noqa: GS030 - matches canonical tensor input parameter name.
    residual: Any,
    weight: Any,
    gate_proj: Any,
    up_proj: Any,
    eps: float = 1e-6,
) -> Any:
    """Computes fused residual-add, RMSNorm, and SwiGLU MLP projection.

    Reference eager baseline. To accelerate on bandwidth-limited unified
    memory (e.g., GB10 ``sm_121``), replace with:
      1. A ``@triton.jit`` kernel fusing ``h = x + residual`` and FP32-accum
         RMSNorm in a single DRAM pass (avoiding materializing ``h``).
      2. A combined ``[gate_proj; up_proj]`` matmul or tiled Triton epilogue
         fusing ``silu(gate) * up`` without writing intermediate projections.

    Args:
      x: Input activation BF16 CUDA tensor of shape ``(tokens, hidden_dim)``.
      residual: Residual BF16 CUDA tensor of shape ``(tokens, hidden_dim)``.
      weight: RMSNorm BF16 scale tensor of shape ``(hidden_dim,)``.
      gate_proj: Gate projection BF16 tensor of shape
        ``(intermediate_dim, hidden_dim)``.
      up_proj: Up projection BF16 tensor of shape
        ``(intermediate_dim, hidden_dim)``.
      eps: Numerical stability epsilon added inside the RMS denominator.

    Returns:
      BF16 CUDA tensor of shape ``(tokens, intermediate_dim)`` equal to
      ``silu(normed @ gate_proj.T) * (normed @ up_proj.T)``.
    """
    torch_mod = importlib.import_module("torch")
    nn_functional = importlib.import_module("torch.nn.functional")

    hidden = x + residual
    hidden_fp32 = hidden.float()
    inv_rms = torch_mod.rsqrt(
        hidden_fp32.pow(2).mean(dim=-1, keepdim=True) + eps
    )
    normed = (hidden_fp32 * inv_rms).to(x.dtype) * weight
    gate = nn_functional.linear(normed, gate_proj)
    up = nn_functional.linear(normed, up_proj)
    return nn_functional.silu(gate) * up


# EVOLVE-BLOCK-END
