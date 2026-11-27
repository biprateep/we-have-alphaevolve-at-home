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

"""Deterministic evaluator for MoE expert load-balancing placement."""

import dataclasses
import importlib.util
import math
import pathlib
import time
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclasses.dataclass(frozen=True)
class _WorkloadScenario:
    """One synthetic Mixture-of-Experts routing load workload.

    Attributes:
      name: Descriptive workload name.
      loads: Positive routing loads of shape ``(num_layers, num_experts)``.
      num_gpus: Number of expert-parallel GPUs.
      num_replicas_per_gpu: Physical expert slots available on each GPU.
    """

    name: str
    loads: npt.NDArray[np.float64]
    num_gpus: int
    num_replicas_per_gpu: int


def _build_scenarios() -> list[_WorkloadScenario]:
    """Generates deterministic Zipfian, bursty, and outlier MoE workloads."""
    rng = np.random.default_rng(20261128)
    scenarios: list[_WorkloadScenario] = []

    zipf_ranks = np.arange(1, 33, dtype=np.float64)
    zipf_base = 1.0 / np.power(zipf_ranks, 1.15)
    zipf_loads = np.empty((8, 32), dtype=np.float64)
    for layer in range(8):
        perm = rng.permutation(32)
        noise = rng.uniform(0.85, 1.15, size=32)
        zipf_loads[layer] = zipf_base[perm] * noise * 1000.0
    scenarios.append(_WorkloadScenario("zipf_32e_8g", zipf_loads, 8, 5))

    bursty = rng.lognormal(mean=2.0, sigma=1.1, size=(8, 64))
    for layer in range(8):
        hot = rng.choice(64, size=4, replace=False)
        bursty[layer, hot] *= rng.uniform(5.0, 9.0, size=4)
    scenarios.append(_WorkloadScenario("bursty_64e_8g", bursty, 8, 10))

    heavy_tail = np.empty((8, 64), dtype=np.float64)
    ranks_64 = np.arange(1, 65, dtype=np.float64)
    power_law = 1.0 / np.power(ranks_64, 1.35)
    for layer in range(8):
        perm = rng.permutation(64)
        heavy_tail[layer] = power_law[perm] * rng.uniform(0.8, 1.2, size=64)
        heavy_tail[layer] *= 5000.0
    scenarios.append(_WorkloadScenario("powerlaw_64e_8g", heavy_tail, 8, 10))

    outliers = rng.uniform(80.0, 140.0, size=(6, 48))
    for layer in range(6):
        spikes = rng.choice(48, size=3, replace=False)
        outliers[layer, spikes] = rng.uniform(900.0, 1600.0, size=3)
    scenarios.append(_WorkloadScenario("outlier_48e_8g", outliers, 8, 7))
    return scenarios


def _load_place_experts(program_path: pathlib.Path) -> Any:
    """Dynamically imports ``place_experts`` from a candidate file."""
    spec = importlib.util.spec_from_file_location(
        "candidate_moe_placement",
        program_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, "place_experts", None)
    if not callable(func):
        raise RuntimeError(
            "Candidate program must define callable place_experts("
            "loads, num_gpus, num_replicas_per_gpu)."
        )
    return func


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


def _score_scenario(
    scenario: _WorkloadScenario,
    placement_raw: Any,
) -> tuple[list[float], list[float], list[float]]:
    """Validates one placement array and computes per-layer balance metrics."""
    expected_shape = (
        scenario.loads.shape[0],
        scenario.num_gpus,
        scenario.num_replicas_per_gpu,
    )
    placement = np.asarray(placement_raw)
    if not np.issubdtype(placement.dtype, np.integer):
        raise ValueError(
            f"{scenario.name}: placement must have integer dtype, "
            f"got {placement.dtype}."
        )
    if placement.shape != expected_shape:
        raise ValueError(
            f"{scenario.name}: expected shape {expected_shape}, "
            f"got {placement.shape}."
        )
    num_layers, num_experts = scenario.loads.shape
    extra_slots = max(
        1, scenario.num_gpus * scenario.num_replicas_per_gpu - num_experts
    )
    mean_over_max: list[float] = []
    min_over_max: list[float] = []
    concentrations: list[float] = []

    for layer_idx in range(num_layers):
        layer_plan = placement[layer_idx]
        if (
            int(np.min(layer_plan)) < 0
            or int(np.max(layer_plan)) >= num_experts
        ):
            raise ValueError(
                f"{scenario.name}[layer {layer_idx}]: expert index out of "
                f"range [0, {num_experts})."
            )
        counts = np.bincount(layer_plan.ravel(), minlength=num_experts)
        if np.any(counts == 0):
            missing = int(np.sum(counts == 0))
            raise ValueError(
                f"{scenario.name}[layer {layer_idx}]: {missing} logical "
                "experts received zero replicas."
            )
        per_replica = scenario.loads[layer_idx] / counts.astype(np.float64)
        gpu_loads = np.sum(per_replica[layer_plan], axis=1)
        max_load = float(np.max(gpu_loads))
        mean_over_max.append(float(np.mean(gpu_loads)) / max_load)
        min_over_max.append(float(np.min(gpu_loads)) / max_load)
        max_extra = float(np.max(counts) - 1)
        concentrations.append(min(1.0, max_extra / float(extra_slots)))

    return mean_over_max, min_over_max, concentrations


def evaluate(program_path: str) -> dict[str, Any]:
    """Evaluates an MoE expert placement algorithm across synthetic workloads.

    Args:
      program_path: Filesystem path to the candidate Python script.

    Returns:
      Evaluation dictionary with ``passed``, higher-is-better ``score``,
      higher-is-better ``metrics``, MAP-Elites ``features``, ``diagnostics``,
      and ``error``.
    """
    try:
        place_fn = _load_place_experts(pathlib.Path(program_path))
    except Exception as exc:  # noqa: BLE001 - isolates untrusted candidate load.
        return _failure_result(f"Failed to import candidate: {exc}", str(exc))

    all_mean_max: list[float] = []
    all_min_max: list[float] = []
    all_conc: list[float] = []
    scenario_scores: dict[str, float] = {}
    total_runtime_s = 0.0

    for scenario in _build_scenarios():
        t0 = time.perf_counter()
        try:
            placement = place_fn(
                scenario.loads.copy(),
                scenario.num_gpus,
                scenario.num_replicas_per_gpu,
            )
            elapsed = time.perf_counter() - t0
            total_runtime_s += elapsed
            m_max, min_max, conc = _score_scenario(scenario, placement)
        except Exception as exc:  # noqa: BLE001 - isolates candidate runtime.
            return _failure_result(
                f"Failed on {scenario.name}: {type(exc).__name__}: {exc}",
                f"{type(exc).__name__}: {exc}",
            )
        all_mean_max.extend(m_max)
        all_min_max.extend(min_max)
        all_conc.extend(conc)
        scenario_scores[scenario.name] = float(np.mean(m_max))

    mean_balance = float(np.mean(all_mean_max))
    min_balance = float(np.mean(all_min_max))
    worst_layer = float(np.min(all_mean_max))
    latency_ms = total_runtime_s * 1000.0
    latency_penalty = 0.05 * max(0.0, total_runtime_s - 0.05)
    score = mean_balance - latency_penalty

    breakdown = ", ".join(
        f"{name}={val:.4f}" for name, val in scenario_scores.items()
    )
    diagnostics = (
        f"MoE placement across {len(scenario_scores)} workloads "
        f"({len(all_mean_max)} layers): mean/max balance={mean_balance:.5f}, "
        f"min/max balance={min_balance:.5f}, worst layer={worst_layer:.5f}, "
        f"latency={latency_ms:.2f}ms. Breakdown: {breakdown}."
    )
    return {
        "passed": True,
        "score": float(score),
        "metrics": {
            "mean_over_max_balance": mean_balance,
            "min_over_max_balance": min_balance,
            "worst_layer_balance": worst_layer,
            "neg_latency_ms": -latency_ms,
        },
        "features": {
            "max_replica_concentration": float(np.mean(all_conc)),
            "log10_latency_ms": math.log10(max(latency_ms, 0.01)),
        },
        "diagnostics": diagnostics,
        "error": None,
    }
