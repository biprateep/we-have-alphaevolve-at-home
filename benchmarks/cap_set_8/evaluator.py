# Copyright 2026 local-alphaevolve contributors
# SPDX-License-Identifier: Apache-2.0

"""Evaluator for the FunSearch Cap Set in F_3^8 benchmark."""

import importlib.util
import pathlib
import time
from typing import Any

import numpy as np
import numpy.typing as npt

DIMENSION = 8
NUM_VECTORS = 3**DIMENSION
PRIOR_SOTA = 496
FUNSEARCH_SOTA = 512

IntArray = npt.NDArray[np.int32]
FloatArray = npt.NDArray[np.float64]


def _fail_result(message: str, elapsed_s: float) -> dict[str, Any]:
    """Builds a failed evaluation payload."""
    return {
        "passed": False,
        "score": float("-inf"),
        "metrics": {},
        "features": {},
        "diagnostics": message,
        "error": message,
        "runtime_seconds": elapsed_s,
    }


def _build_f3_space() -> tuple[IntArray, IntArray]:
    """Builds all 3^8 vectors in F_3^8 and base-3 index powers."""
    powers = (3 ** np.arange(DIMENSION - 1, -1, -1, dtype=np.int32)).astype(
        np.int32
    )
    indices = np.arange(NUM_VECTORS, dtype=np.int32)
    vectors = ((indices[:, None] // powers[None, :]) % 3).astype(np.int32)
    return vectors, powers


def _load_priority(program_path: pathlib.Path) -> Any:
    """Dynamically imports ``priority`` from a candidate program file."""
    spec = importlib.util.spec_from_file_location(
        "candidate_cap_set_8",
        program_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    priority_fn = getattr(module, "priority", None)
    if not callable(priority_fn):
        raise RuntimeError(
            "Candidate program must define priority(vectors) -> ndarray."
        )
    return priority_fn


def _greedy_cap_set(
    vectors: IntArray,
    powers: IntArray,
    priorities: FloatArray,
) -> tuple[IntArray, IntArray]:
    """Runs vectorized greedy cap-set elimination over F_3^8."""
    order = np.argsort(-priorities, kind="mergesort")
    blocked = np.zeros(NUM_VECTORS, dtype=np.bool_)
    selected_vecs = np.empty((600, DIMENSION), dtype=np.int32)
    selected_ids = np.empty(600, dtype=np.int32)
    count = 0
    for idx in order:
        if blocked[idx]:
            continue
        vec = vectors[idx]
        if count > 0:
            third = (-(selected_vecs[:count] + vec)) % 3
            blocked[third @ powers] = True
        blocked[idx] = True
        selected_vecs[count] = vec
        selected_ids[count] = int(idx)
        count += 1
    return selected_vecs[:count], selected_ids[:count]


def _verify_cap_set(
    selected_vecs: IntArray,
    selected_ids: IntArray,
    powers: IntArray,
) -> bool:
    """Verifies that no three distinct selected vectors form an affine line."""
    membership = np.zeros(NUM_VECTORS, dtype=np.bool_)
    membership[selected_ids] = True
    count = len(selected_ids)
    for i in range(count):
        if i + 1 >= count:
            continue
        third = (-(selected_vecs[i] + selected_vecs[i + 1 :])) % 3
        if membership[third @ powers].any():
            return False
    return True


def _validate_priorities(
    raw_output: Any,
) -> tuple[FloatArray | None, str | None]:
    """Validates priority scores shape and finiteness."""
    try:
        scores = np.asarray(raw_output, dtype=np.float64)
    except (TypeError, ValueError) as error:
        return None, f"priority() output is not convertible to float64: {error}"
    if scores.shape != (NUM_VECTORS,):
        return (
            None,
            f"Expected priority shape ({NUM_VECTORS},), got {scores.shape}.",
        )
    if not np.isfinite(scores).all():
        return None, "priority() returned NaN or infinite scores."
    return scores, None


def _summarize_cap_set(
    selected_vecs: IntArray,
    priorities: FloatArray,
    elapsed: float,
) -> dict[str, Any]:
    """Builds the scored evaluation payload for a verified cap set."""
    cap_size = int(selected_vecs.shape[0])
    weights = (selected_vecs != 0).sum(axis=1)
    mean_weight = float(np.mean(weights)) if weights.size else 0.0
    zero_fracs = (selected_vecs == 0).mean(axis=0)
    zero_coord_std = float(np.std(zero_fracs))
    unique_priorities = int(np.unique(priorities).size)
    weight_hist = {
        int(w): int(np.sum(weights == w))
        for w in range(DIMENSION + 1)
        if np.any(weights == w)
    }

    diagnostics = (
        f"Cap set size={cap_size} / {FUNSEARCH_SOTA} FunSearch SOTA "
        f"(prior SOTA={PRIOR_SOTA}, gap_to_512={FUNSEARCH_SOTA - cap_size}). "
        f"Mean Hamming weight={mean_weight:.2f}, per-coord zero std="
        f"{zero_coord_std:.3f}, unique priority values={unique_priorities}/"
        f"{NUM_VECTORS}. Weight histogram={weight_hist}. "
        f"Runtime={elapsed:.3f}s."
    )
    return {
        "passed": True,
        "score": float(cap_size),
        "metrics": {
            "cap_set_size": float(cap_size),
            "ratio_to_sota": float(cap_size / FUNSEARCH_SOTA),
            "neg_runtime_s": -float(elapsed),
        },
        "features": {
            "mean_hamming_weight": mean_weight,
            "zero_coord_std": zero_coord_std,
        },
        "diagnostics": diagnostics,
        "error": None,
        "runtime_seconds": float(elapsed),
    }


def evaluate(program_path: str) -> dict[str, Any]:
    """Evaluates a cap-set priority heuristic on F_3^8.

    Args:
      program_path: Path to the candidate Python script.

    Returns:
      Evaluation dictionary with ``passed``, ``score`` (cap set cardinality),
      higher-is-better ``metrics``, MAP-Elites ``features``, and diagnostics.
    """
    start_time = time.perf_counter()
    vectors, powers = _build_f3_space()
    try:
        priority_fn = _load_priority(pathlib.Path(program_path))
        raw_priorities = priority_fn(vectors.copy())
    except Exception as error:  # noqa: BLE001 - isolates candidate errors.
        elapsed = time.perf_counter() - start_time
        return _fail_result(
            f"Candidate execution failed: {type(error).__name__}: {error}",
            elapsed,
        )

    priorities, err = _validate_priorities(raw_priorities)
    if err is not None or priorities is None:
        return _fail_result(
            err or "Invalid priority output.", time.perf_counter() - start_time
        )

    selected_vecs, selected_ids = _greedy_cap_set(vectors, powers, priorities)
    if not _verify_cap_set(selected_vecs, selected_ids, powers):
        return _fail_result(
            "Internal verification failed: constructed set contains a line.",
            time.perf_counter() - start_time,
        )
    return _summarize_cap_set(
        selected_vecs, priorities, time.perf_counter() - start_time
    )
