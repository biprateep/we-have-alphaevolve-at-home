# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 local-alphaevolve contributors.

"""Deterministic evaluator for the online 1D bin-packing task."""

import importlib.util
import math
import pathlib
import time
from typing import Any

import numpy as np

BIN_CAPACITY = 1.0
CAPACITY_TOLERANCE = 1e-9


def _generate_instances() -> list[tuple[str, list[float]]]:
    """Generates a deterministic benchmark suite of online bin-packing streams.

    Returns:
        List of ``(distribution_name, item_sizes)`` pairs where each item size
        lies in ``(0.0, 1.0]``.
    """
    rng = np.random.default_rng(20260514)
    instances: list[tuple[str, list[float]]] = []

    for index in range(4):
        items = rng.uniform(0.08, 0.88, size=100)
        instances.append((f"uniform_{index}", items.tolist()))

    for index in range(4):
        large = rng.uniform(0.51, 0.82, size=45)
        small = rng.uniform(0.12, 0.44, size=65)
        combined = np.concatenate([large, small])
        rng.shuffle(combined)
        instances.append((f"bimodal_{index}", combined.tolist()))

    for index in range(4):
        skewed = np.clip(rng.beta(1.4, 2.6, size=110) * 0.92 + 0.05, 0.05, 0.97)
        instances.append((f"skewed_{index}", skewed.tolist()))

    return instances


def _load_select_bin(program_path: pathlib.Path) -> Any:
    """Dynamically imports ``select_bin`` from a candidate program file.

    Args:
        program_path: Path to the candidate Python file.

    Returns:
        The callable ``select_bin`` attribute from the loaded module.

    Raises:
        RuntimeError: If the module cannot be loaded or lacks ``select_bin``.
    """
    spec = importlib.util.spec_from_file_location(
        "candidate_bin_packing",
        program_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    select_bin = getattr(module, "select_bin", None)
    if not callable(select_bin):
        raise RuntimeError(
            "Candidate program must define a callable select_bin("
            "item_size, bin_remaining) function."
        )
    return select_bin


def _pack_instance(
    select_bin: Any,
    instance_name: str,
    items: list[float],
) -> tuple[list[float], str | None]:
    """Runs a candidate heuristic on a single bin-packing stream.

    Args:
        select_bin: Candidate callable returning a bin index or ``-1``.
        instance_name: Name of the benchmark stream for diagnostics.
        items: Sequence of item sizes to pack online.

    Returns:
        Tuple ``(bin_remaining, error_message)``. When ``error_message`` is not
        ``None``, packing terminated early due to an invalid action.
    """
    bin_remaining: list[float] = []
    for item_index, item_size in enumerate(items):
        chosen = select_bin(float(item_size), tuple(bin_remaining))
        if isinstance(chosen, bool) or not isinstance(
            chosen,
            (int, np.integer),
        ):
            return (
                [],
                f"{instance_name}[item {item_index}]: select_bin returned "
                f"non-integer {chosen!r}.",
            )
        bin_index = int(chosen)
        if bin_index == -1:
            bin_remaining.append(BIN_CAPACITY - item_size)
            continue
        if bin_index < 0 or bin_index >= len(bin_remaining):
            return (
                [],
                f"{instance_name}[item {item_index}]: invalid bin index "
                f"{bin_index} for {len(bin_remaining)} open bins.",
            )
        if bin_remaining[bin_index] + CAPACITY_TOLERANCE < item_size:
            return (
                [],
                f"{instance_name}[item {item_index}]: overflow placing "
                f"item={item_size:.4f} into bin {bin_index} with "
                f"remaining={bin_remaining[bin_index]:.4f}.",
            )
        bin_remaining[bin_index] = max(
            0.0, bin_remaining[bin_index] - item_size
        )
    return bin_remaining, None


def evaluate(program_path: str) -> dict[str, Any]:
    """Evaluates an online 1D bin-packing heuristic on synthetic streams.

    Args:
        program_path: Filesystem path to the candidate Python script.

    Returns:
        Evaluation dictionary containing ``passed``, ``score`` (overall packing
        efficiency in ``[0, 1]``), ``metrics``, ``features``, ``diagnostics``,
        and ``error``.
    """
    start_time = time.perf_counter()
    try:
        select_bin = _load_select_bin(pathlib.Path(program_path))
    except Exception as exc:  # noqa: BLE001 - isolates untrusted candidate load.
        return {
            "passed": False,
            "score": float("-inf"),
            "metrics": {},
            "features": {},
            "diagnostics": f"Failed to import candidate: {exc}",
            "error": str(exc),
        }

    instances = _generate_instances()
    total_item_volume = 0.0
    total_bins_used = 0
    total_lower_bound = 0
    all_wastes: list[float] = []
    family_stats: dict[str, list[float]] = {
        "uniform": [],
        "bimodal": [],
        "skewed": [],
    }

    for instance_name, items in instances:
        try:
            remaining, err = _pack_instance(select_bin, instance_name, items)
        except Exception as exc:  # noqa: BLE001 - isolates untrusted execution.
            return {
                "passed": False,
                "score": float("-inf"),
                "metrics": {},
                "features": {},
                "diagnostics": (
                    f"Exception while packing {instance_name}: "
                    f"{type(exc).__name__}: {exc}"
                ),
                "error": f"{type(exc).__name__}: {exc}",
            }
        if err is not None:
            return {
                "passed": False,
                "score": float("-inf"),
                "metrics": {},
                "features": {},
                "diagnostics": err,
                "error": err,
            }

        volume = float(sum(items))
        bins_used = len(remaining)
        lower_bound = math.ceil(volume / BIN_CAPACITY)
        total_item_volume += volume
        total_bins_used += bins_used
        total_lower_bound += lower_bound
        all_wastes.extend(remaining)
        family = instance_name.split("_", maxsplit=1)[0]
        family_stats[family].append(volume / (bins_used * BIN_CAPACITY))

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    efficiency = total_item_volume / (total_bins_used * BIN_CAPACITY)
    waste_array = np.asarray(all_wastes, dtype=np.float64)
    mean_waste = float(np.mean(waste_array)) if waste_array.size else 0.0
    bin_variance = float(np.var(waste_array)) if waste_array.size else 0.0
    excess_bins = total_bins_used - total_lower_bound

    breakdown = ", ".join(
        f"{family}={float(np.mean(vals)):.4f}"
        for family, vals in family_stats.items()
    )
    diagnostics = (
        f"Packed {len(instances)} streams using {total_bins_used} bins "
        f"(L1 lower bound={total_lower_bound}, excess={excess_bins}). "
        f"Overall efficiency={efficiency:.5f}; family efficiency: {breakdown}. "
        f"Mean leftover waste={mean_waste:.4f}, waste variance="
        f"{bin_variance:.4f}."
    )

    return {
        "passed": True,
        "score": float(efficiency),
        "metrics": {
            "efficiency": float(efficiency),
            "bins_used": float(total_bins_used),
            "runtime_ms": float(elapsed_ms),
        },
        "features": {
            "mean_waste": mean_waste,
            "bin_variance": bin_variance,
        },
        "diagnostics": diagnostics,
        "error": None,
    }
