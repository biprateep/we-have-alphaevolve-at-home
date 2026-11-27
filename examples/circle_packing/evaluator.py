# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Adapted from Google DeepMind's alphaevolve circle packing evaluation logic.
"""Evaluator for packing 16 non-overlapping circles inside a unit square."""

import importlib.util
import pathlib
import time
from typing import Any

import numpy as np
import numpy.typing as npt

NUM_CIRCLES = 16
GEOMETRY_TOLERANCE = 1e-9


def _load_constructor(program_path: pathlib.Path) -> Any:
    """Dynamically imports ``construct_packing`` from a candidate script.

    Args:
        program_path: Path to the candidate Python file.

    Returns:
        Callable ``construct_packing`` function.

    Raises:
        RuntimeError: If the module fails to load or lacks
            ``construct_packing``.
    """
    spec = importlib.util.spec_from_file_location(
        "candidate_circle_packing",
        program_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    constructor = getattr(module, "construct_packing", None)
    if not callable(constructor):
        raise RuntimeError(
            "Candidate program must define construct_packing(num_circles)."
        )
    return constructor


def _validate_geometry(
    centers: npt.NDArray[np.float64],
    radii: npt.NDArray[np.float64],
) -> tuple[str | None, float]:
    """Verifies boundary containment and pairwise non-overlap constraints.

    Args:
        centers: Circle center coordinates of shape ``(NUM_CIRCLES, 2)``.
        radii: Circle radii of shape ``(NUM_CIRCLES,)``.

    Returns:
        Tuple ``(violation_message, min_pair_gap)``. ``violation_message`` is
        ``None`` when all constraints are satisfied.
    """
    if centers.shape != (NUM_CIRCLES, 2):
        return (
            f"Expected centers shape ({NUM_CIRCLES}, 2), got {centers.shape}.",
            float("-inf"),
        )
    if radii.shape != (NUM_CIRCLES,):
        return (
            f"Expected radii shape ({NUM_CIRCLES},), got {radii.shape}.",
            float("-inf"),
        )
    if not np.isfinite(centers).all():
        return "Non-finite values detected in centers.", float("-inf")
    if not np.isfinite(radii).all():
        return "Non-finite values detected in radii.", float("-inf")
    if (radii < 0.0).any():
        bad_index = int(np.argmin(radii))
        return (
            f"Negative radius for circle {bad_index}: "
            f"r={float(radii[bad_index]):.6f}.",
            float("-inf"),
        )

    for i in range(NUM_CIRCLES):
        x_coord = float(centers[i, 0])
        y_coord = float(centers[i, 1])
        radius = float(radii[i])
        if (
            x_coord - radius < -GEOMETRY_TOLERANCE
            or x_coord + radius > 1.0 + GEOMETRY_TOLERANCE
            or y_coord - radius < -GEOMETRY_TOLERANCE
            or y_coord + radius > 1.0 + GEOMETRY_TOLERANCE
        ):
            return (
                f"Boundary violation for circle {i}: "
                f"center=({x_coord:.5f}, {y_coord:.5f}), radius={radius:.5f}.",
                float("-inf"),
            )

    min_gap = float("inf")
    for i in range(NUM_CIRCLES):
        for j in range(i + 1, NUM_CIRCLES):
            dist = float(np.linalg.norm(centers[i] - centers[j]))
            gap = dist - (float(radii[i]) + float(radii[j]))
            if gap < -GEOMETRY_TOLERANCE:
                return (
                    f"Overlap violation between circles {i} and {j}: "
                    f"dist={dist:.6f}, r_i+r_j="
                    f"{float(radii[i] + radii[j]):.6f}, overlap={-gap:.6e}.",
                    gap,
                )
            min_gap = min(min_gap, gap)

    return None, min_gap


def evaluate(program_path: str) -> dict[str, Any]:
    """Evaluates a candidate circle packing construction for 16 circles.

    Args:
        program_path: Filesystem path to the candidate Python script.

    Returns:
        Evaluation dictionary with ``passed``, ``score`` (``sum_of_radii``),
        ``metrics``, ``features``, ``diagnostics``, and ``error``.
    """
    start_time = time.perf_counter()
    try:
        constructor = _load_constructor(pathlib.Path(program_path))
        result = constructor(NUM_CIRCLES)
    except Exception as exc:  # noqa: BLE001 - isolates untrusted candidate code.
        return {
            "passed": False,
            "score": float("-inf"),
            "metrics": {},
            "features": {},
            "diagnostics": (
                f"Candidate execution failed: {type(exc).__name__}: {exc}"
            ),
            "error": f"{type(exc).__name__}: {exc}",
        }

    if not isinstance(result, tuple) or len(result) not in (2, 3):
        err = (
            "construct_packing must return (centers, radii, sum_of_radii) or "
            "(centers, radii)."
        )
        return {
            "passed": False,
            "score": float("-inf"),
            "metrics": {},
            "features": {},
            "diagnostics": err,
            "error": err,
        }

    centers = np.asarray(result[0], dtype=np.float64)
    radii = np.asarray(result[1], dtype=np.float64)
    violation, min_gap = _validate_geometry(centers, radii)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    if violation is not None:
        return {
            "passed": False,
            "score": float("-inf"),
            "metrics": {"runtime_ms": elapsed_ms},
            "features": {},
            "diagnostics": violation,
            "error": violation,
        }

    sum_of_radii = float(np.sum(radii))
    area_coverage = float(np.sum(np.pi * np.square(radii)))
    min_radius = float(np.min(radii))
    max_radius = float(np.max(radii))
    radius_std = float(np.std(radii))
    diagnostics = (
        f"Valid packing of {NUM_CIRCLES} circles: "
        f"sum_of_radii={sum_of_radii:.6f}, area_coverage={area_coverage:.4f}, "
        f"min_r={min_radius:.4f}, max_r={max_radius:.4f}, "
        f"radius_std={radius_std:.4f}, min_pair_gap={min_gap:.5f}."
    )

    return {
        "passed": True,
        "score": sum_of_radii,
        "metrics": {
            "sum_of_radii": sum_of_radii,
            "area_coverage": area_coverage,
            "min_radius": min_radius,
            "runtime_ms": elapsed_ms,
        },
        "features": {
            "radius_std": radius_std,
            "area_coverage": area_coverage,
        },
        "diagnostics": diagnostics,
        "error": None,
    }
