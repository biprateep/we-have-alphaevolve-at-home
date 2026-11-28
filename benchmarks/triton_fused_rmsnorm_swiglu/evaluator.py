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

"""GPU correctness and latency evaluator for fused RMSNorm + SwiGLU kernels."""

import importlib
import importlib.util
import math
import pathlib
from typing import Any

import numpy as np

MAX_ABS_ERR_TOLERANCE = 2.0e-2
REL_L2_TOLERANCE = 1.5e-2
EPS = 1e-6
WARMUP_ITERS = 10
BENCH_ITERS = 30
# Four realistic LLM prefill/decode shapes: (tokens, hidden, intermediate).
SHAPES: tuple[tuple[int, int, int], ...] = (
    (128, 2048, 5632),
    (512, 2048, 5632),
    (1024, 4096, 11008),
    (2048, 4096, 14336),
)


def _failure_result(diagnostics: str, error: str) -> dict[str, Any]:
    """Constructs a standardized failing evaluation dictionary."""
    return {
        "passed": False,
        "score": float("-inf"),
        "metrics": {},
        "features": {},
        "diagnostics": diagnostics,
        "error": error,
    }


def _import_gpu_stack() -> tuple[Any, Any, Any] | None:
    """Imports ``(torch, torch.nn.functional, triton)`` when CUDA is ready."""
    try:
        torch_mod = importlib.import_module("torch")
        nn_functional = importlib.import_module("torch.nn.functional")
        triton_mod = importlib.import_module("triton")
    except ImportError:
        return None
    if not torch_mod.cuda.is_available():
        return None
    return torch_mod, nn_functional, triton_mod


def _load_kernel_fn(program_path: pathlib.Path) -> Any:
    """Dynamically imports ``fused_rmsnorm_residual_swiglu`` from candidate."""
    spec = importlib.util.spec_from_file_location(
        "candidate_rmsnorm_swiglu",
        program_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, "fused_rmsnorm_residual_swiglu", None)
    if not callable(func):
        raise RuntimeError(
            "Candidate program must define callable "
            "fused_rmsnorm_residual_swiglu("
            "x, residual, weight, gate_proj, up_proj, eps)."
        )
    return func


def _eager_reference(
    torch_mod: Any,
    nn_functional: Any,
    inputs: tuple[Any, Any, Any, Any, Any],
) -> Any:
    """Runs the baseline PyTorch eager BF16 implementation."""
    x_act, residual, weight, gate_proj, up_proj = inputs
    hidden = x_act + residual
    hidden_fp32 = hidden.float()
    inv_rms = torch_mod.rsqrt(
        hidden_fp32.pow(2).mean(dim=-1, keepdim=True) + EPS
    )
    normed = (hidden_fp32 * inv_rms).to(x_act.dtype) * weight
    gate = nn_functional.linear(normed, gate_proj)
    up = nn_functional.linear(normed, up_proj)
    return nn_functional.silu(gate) * up


def _fp32_reference(
    torch_mod: Any,
    nn_functional: Any,
    inputs: tuple[Any, Any, Any, Any, Any],
) -> Any:
    """Computes high-precision FP32 reference output for accuracy checks."""
    x_act, residual, weight, gate_proj, up_proj = inputs
    hidden = x_act.float() + residual.float()
    inv_rms = torch_mod.rsqrt(hidden.pow(2).mean(dim=-1, keepdim=True) + EPS)
    normed = hidden * inv_rms * weight.float()
    gate = nn_functional.linear(normed, gate_proj.float())
    up = nn_functional.linear(normed, up_proj.float())
    return nn_functional.silu(gate) * up


def _make_inputs(
    torch_mod: Any,
    tokens: int,
    hidden_dim: int,
    intermediate_dim: int,
) -> tuple[Any, Any, Any, Any, Any]:
    """Generates deterministic BF16 CUDA input tensors for one LLM shape."""
    gen = torch_mod.Generator(device="cuda").manual_seed(
        tokens * 31 + hidden_dim * 17 + intermediate_dim
    )
    scale_proj = 0.35 / math.sqrt(float(hidden_dim))
    dtype = torch_mod.bfloat16
    x_act = (
        torch_mod.randn(
            (tokens, hidden_dim), generator=gen, device="cuda", dtype=dtype
        )
        * 0.5
    )
    residual = (
        torch_mod.randn(
            (tokens, hidden_dim), generator=gen, device="cuda", dtype=dtype
        )
        * 0.5
    )
    weight = torch_mod.ones(
        (hidden_dim,), device="cuda", dtype=dtype
    ) + 0.1 * torch_mod.randn(
        (hidden_dim,), generator=gen, device="cuda", dtype=dtype
    )
    gate_proj = (
        torch_mod.randn(
            (intermediate_dim, hidden_dim),
            generator=gen,
            device="cuda",
            dtype=dtype,
        )
        * scale_proj
    )
    up_proj = (
        torch_mod.randn(
            (intermediate_dim, hidden_dim),
            generator=gen,
            device="cuda",
            dtype=dtype,
        )
        * scale_proj
    )
    return x_act, residual, weight, gate_proj, up_proj


def _time_cuda_ms(torch_mod: Any, call_fn: Any) -> float:
    """Measures median GPU latency in milliseconds using CUDA events."""
    for _ in range(WARMUP_ITERS):
        call_fn()
    torch_mod.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(BENCH_ITERS):
        start_ev = torch_mod.cuda.Event(enable_timing=True)
        end_ev = torch_mod.cuda.Event(enable_timing=True)
        start_ev.record()
        call_fn()
        end_ev.record()
        torch_mod.cuda.synchronize()
        times_ms.append(float(start_ev.elapsed_time(end_ev)))
    return float(np.median(times_ms))


def _algorithmic_bytes(
    tokens: int,
    hidden_dim: int,
    intermediate_dim: int,
) -> float:
    """Minimum BF16 bytes transferred by a perfectly fused kernel."""
    elem_bytes = 2.0
    read_elements = (
        2 * tokens * hidden_dim + hidden_dim + 2 * intermediate_dim * hidden_dim
    )
    write_elements = tokens * intermediate_dim
    return float(read_elements + write_elements) * elem_bytes


def _benchmark_shape(
    torch_mod: Any,
    nn_functional: Any,
    candidate_fn: Any,
    shape: tuple[int, int, int],
) -> tuple[float, float, float, str]:
    """Verifies accuracy and benchmarks one ``(T, H, I)`` LLM shape."""
    tokens, hidden_dim, intermediate_dim = shape
    inputs = _make_inputs(torch_mod, tokens, hidden_dim, intermediate_dim)
    x_act, residual, weight, gate_proj, up_proj = inputs
    with torch_mod.no_grad():
        ref_fp32 = _fp32_reference(torch_mod, nn_functional, inputs)
        cand_out = candidate_fn(
            x_act, residual, weight, gate_proj, up_proj, EPS
        )
        if tuple(cand_out.shape) != (tokens, intermediate_dim):
            raise ValueError(
                f"Shape {shape}: expected output {(tokens, intermediate_dim)}, "
                f"got {tuple(cand_out.shape)}."
            )
        if cand_out.dtype != torch_mod.bfloat16:
            raise ValueError(
                f"Shape {shape}: expected bfloat16, got {cand_out.dtype}."
            )
        if not bool(torch_mod.isfinite(cand_out).all().item()):
            raise ValueError(f"Shape {shape}: output contains NaN or Inf.")
        diff = (cand_out.float() - ref_fp32).abs()
        max_abs_err = float(diff.max().item())
        ref_norm = float(ref_fp32.pow(2).sum().sqrt().item()) + 1e-8
        rel_l2_err = float(diff.pow(2).sum().sqrt().item()) / ref_norm
        if max_abs_err > MAX_ABS_ERR_TOLERANCE or rel_l2_err > REL_L2_TOLERANCE:
            raise ValueError(
                f"Shape {shape}: max_abs_err={max_abs_err:.5f} "
                f"(tol {MAX_ABS_ERR_TOLERANCE:.5f}), "
                f"rel_l2={rel_l2_err:.5f} (tol {REL_L2_TOLERANCE:.5f})."
            )
        eager_ms = _time_cuda_ms(
            torch_mod,
            lambda: _eager_reference(torch_mod, nn_functional, inputs),
        )
        cand_ms = _time_cuda_ms(
            torch_mod,
            lambda: candidate_fn(
                x_act, residual, weight, gate_proj, up_proj, EPS
            ),
        )
    speedup = eager_ms / max(cand_ms, 1e-6)
    bw_gbps = _algorithmic_bytes(tokens, hidden_dim, intermediate_dim) / (
        max(cand_ms, 1e-6) * 1e6
    )
    summary = (
        f"({tokens}x{hidden_dim}->{intermediate_dim}): "
        f"{cand_ms:.3f}ms vs eager {eager_ms:.3f}ms "
        f"({speedup:.2f}x, {bw_gbps:.1f} GB/s, err={max_abs_err:.4f})"
    )
    return speedup, bw_gbps, max_abs_err, summary


def evaluate(program_path: str) -> dict[str, Any]:
    """Evaluates a fused RMSNorm + Residual + SwiGLU GPU kernel candidate.

    Args:
      program_path: Filesystem path to the candidate Python script.

    Returns:
      Evaluation dictionary with ``passed``, ``score`` (geometric mean speedup
      vs eager PyTorch), higher-is-better ``metrics``, MAP-Elites ``features``,
      ``diagnostics``, and ``error``. If CUDA/PyTorch/Triton are unavailable,
      returns a clean non-crashing ``EvalResult`` dict with
      ``error="missing_gpu_deps"``.
    """
    stack = _import_gpu_stack()
    if stack is None:
        return _failure_result(
            "CUDA/PyTorch/Triton unavailable in this interpreter; set "
            "evaluator.python_bin in config.yaml to your GPU venv.",
            "missing_gpu_deps",
        )
    torch_mod, nn_functional, _ = stack

    try:
        candidate_fn = _load_kernel_fn(pathlib.Path(program_path))
    except Exception as exc:  # noqa: BLE001 - isolates untrusted candidate load.
        return _failure_result(f"Failed to import candidate: {exc}", str(exc))

    speedups: list[float] = []
    bandwidths: list[float] = []
    max_errors: list[float] = []
    summaries: list[str] = []

    for shape in SHAPES:
        try:
            speedup, bw_gbps, err, desc = _benchmark_shape(
                torch_mod, nn_functional, candidate_fn, shape
            )
        except Exception as exc:  # noqa: BLE001 - isolates GPU kernel failures.
            return _failure_result(
                f"Kernel failed on shape {shape}: {type(exc).__name__}: {exc}",
                f"{type(exc).__name__}: {exc}",
            )
        speedups.append(speedup)
        bandwidths.append(bw_gbps)
        max_errors.append(err)
        summaries.append(desc)

    geomean_speedup = float(np.exp(np.mean(np.log(np.asarray(speedups)))))
    mean_bw_gbps = float(np.mean(bandwidths))
    worst_err = float(max(max_errors))
    device_name = str(torch_mod.cuda.get_device_name(0))
    diagnostics = (
        f"GPU={device_name}; geomean speedup={geomean_speedup:.3f}x, "
        f"mean effective BW={mean_bw_gbps:.1f} GB/s, "
        f"worst max_abs_err={worst_err:.5f}. "
        f"Per-shape: {'; '.join(summaries)}."
    )
    return {
        "passed": True,
        "score": geomean_speedup,
        "metrics": {
            "speedup_vs_eager": geomean_speedup,
            "effective_bw_gbps": mean_bw_gbps,
            "neg_max_abs_err": -worst_err,
        },
        "features": {
            "effective_bw_gbps": mean_bw_gbps,
            "neg_log10_err": -math.log10(max(worst_err, 1e-6)),
        },
        "diagnostics": diagnostics,
        "error": None,
    }
