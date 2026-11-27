# Copyright 2026 local-alphaevolve contributors
# SPDX-License-Identifier: Apache-2.0

"""Evaluator for the FunSearch Weibull Online Bin Packing benchmark."""

import importlib.util
import math
import pathlib
import time
from typing import Any

import numpy as np
import numpy.typing as npt

BIN_CAPACITY = 100
WEIBULL_SHAPE = 3.0
WEIBULL_SCALE = 45.0
NUM_TRAIN_STREAMS = 5
TRAIN_STREAM_LEN = 5000
NUM_HELDOUT_STREAMS = 3
HELDOUT_STREAM_LEN = 10000

IntArray = npt.NDArray[np.int32]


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


def _generate_weibull_streams() -> tuple[list[IntArray], list[IntArray]]:
    """Generates deterministic Weibull-5k train and Weibull-10k heldout sets."""
    rng = np.random.default_rng(2026)
    train = [
        np.clip(
            np.rint(
                rng.weibull(WEIBULL_SHAPE, size=TRAIN_STREAM_LEN)
                * WEIBULL_SCALE
            ),
            1,
            BIN_CAPACITY,
        ).astype(np.int32)
        for _ in range(NUM_TRAIN_STREAMS)
    ]
    heldout = [
        np.clip(
            np.rint(
                rng.weibull(WEIBULL_SHAPE, size=HELDOUT_STREAM_LEN)
                * WEIBULL_SCALE
            ),
            1,
            BIN_CAPACITY,
        ).astype(np.int32)
        for _ in range(NUM_HELDOUT_STREAMS)
    ]
    return train, heldout


def _load_priority(program_path: pathlib.Path) -> Any:
    """Dynamically imports ``priority`` from a candidate program file."""
    spec = importlib.util.spec_from_file_location(
        "candidate_weibull_bin_packing",
        program_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    priority_fn = getattr(module, "priority", None)
    if not callable(priority_fn):
        raise RuntimeError(
            "Candidate program must define priority(item_size, bins_remaining)."
        )
    return priority_fn


def _pack_stream(
    priority_fn: Any,
    items: IntArray,
) -> tuple[float, float, float, str | None]:
    """Packs one integer Weibull stream using capacity-bucket deduplication."""
    counts = np.zeros(BIN_CAPACITY + 1, dtype=np.int32)
    bins_used = 0
    for raw_item in items:
        item = int(raw_item)
        valid_caps = np.flatnonzero(counts[item:BIN_CAPACITY]) + item
        if not valid_caps.size:
            bins_used += 1
            new_rem = BIN_CAPACITY - item
            if new_rem > 0:
                counts[new_rem] += 1
            continue

        scores = np.asarray(
            priority_fn(float(item), valid_caps.astype(np.float64)),
            dtype=np.float64,
        )
        if scores.shape != valid_caps.shape or not np.isfinite(scores).all():
            return (
                0.0,
                0.0,
                0.0,
                f"priority() returned invalid shape/values {scores.shape} "
                f"for {valid_caps.shape} valid bins.",
            )
        chosen_cap = int(valid_caps[int(np.argmax(scores))])
        counts[chosen_cap] -= 1
        new_rem = chosen_cap - item
        if new_rem > 0:
            counts[new_rem] += 1

    lower_bound = math.ceil(float(np.sum(items)) / BIN_CAPACITY)
    excess_pct = 100.0 * (bins_used - lower_bound) / lower_bound
    open_bins = int(np.sum(counts[1:BIN_CAPACITY]))
    full_frac = (bins_used - open_bins) / max(bins_used, 1)
    total_slack = float(
        np.sum(counts[1:BIN_CAPACITY] * np.arange(1, BIN_CAPACITY))
    )
    mean_slack = total_slack / max(bins_used, 1)
    return excess_pct, mean_slack, full_frac, None


def _evaluate_split(
    priority_fn: Any,
    streams: list[IntArray],
    split_name: str,
) -> tuple[list[float], list[float], list[float], str | None]:
    """Evaluates a heuristic across all streams in one dataset split."""
    excesses: list[float] = []
    slacks: list[float] = []
    full_fracs: list[float] = []
    for idx, items in enumerate(streams):
        try:
            excess, slack, full_frac, err = _pack_stream(priority_fn, items)
        except Exception as error:  # noqa: BLE001 - isolates candidate errors.
            return (
                [],
                [],
                [],
                f"{split_name}[{idx}] raised {type(error).__name__}: {error}",
            )
        if err is not None:
            return [], [], [], f"{split_name}[{idx}]: {err}"
        excesses.append(excess)
        slacks.append(slack)
        full_fracs.append(full_frac)
    return excesses, slacks, full_fracs, None


def _summarize_results(
    train_exc: list[float],
    held_exc: list[float],
    train_slacks: list[float],
    train_full: list[float],
    elapsed: float,
) -> dict[str, Any]:
    """Builds the final scored payload with train and heldout diagnostics."""
    mean_train_exc = float(np.mean(train_exc))
    mean_held_exc = float(np.mean(held_exc))
    gen_gap = abs(mean_held_exc - mean_train_exc)
    mean_slack = float(np.mean(train_slacks))
    full_bin_frac = float(np.mean(train_full))

    diagnostics = (
        f"Weibull-5k train excess={mean_train_exc:.3f}% "
        f"(per-stream: {[round(x, 2) for x in train_exc]}); "
        f"Weibull-10k heldout excess={mean_held_exc:.3f}% "
        f"(per-stream: {[round(x, 2) for x in held_exc]}); "
        f"generalization gap={gen_gap:.3f}%. "
        f"Reference: Best Fit ~4.11%/3.98%, FunSearch ~0.68%/0.32%. "
        f"Mean leftover slack={mean_slack:.2f}/100, exact-full bins="
        f"{full_bin_frac * 100.0:.1f}%, runtime={elapsed:.3f}s."
    )
    return {
        "passed": True,
        "score": -mean_train_exc,
        "metrics": {
            "neg_train_excess_pct": -mean_train_exc,
            "neg_heldout_excess_pct": -mean_held_exc,
            "neg_generalization_gap_pct": -gen_gap,
            "neg_runtime_s": -float(elapsed),
        },
        "features": {
            "mean_leftover_slack": mean_slack,
            "full_bin_fraction": full_bin_frac,
        },
        "diagnostics": diagnostics,
        "error": None,
        "runtime_seconds": float(elapsed),
    }


def evaluate(program_path: str) -> dict[str, Any]:
    """Evaluates a Weibull online bin-packing heuristic on train and heldout.

    Args:
      program_path: Path to the candidate Python script.

    Returns:
      Evaluation dictionary with ``passed``, ``score`` (``-train_excess_pct``,
      higher is better), higher-is-better ``metrics`` (including held-out
      generalization), MAP-Elites ``features``, and diagnostics.
    """
    start_time = time.perf_counter()
    try:
        priority_fn = _load_priority(pathlib.Path(program_path))
    except Exception as error:  # noqa: BLE001 - isolates candidate errors.
        elapsed = time.perf_counter() - start_time
        return _fail_result(
            f"Failed to load candidate: {type(error).__name__}: {error}",
            elapsed,
        )

    train_streams, heldout_streams = _generate_weibull_streams()
    train_exc, train_slacks, train_full, err = _evaluate_split(
        priority_fn, train_streams, "weibull_5k_train"
    )
    if err is not None:
        return _fail_result(err, time.perf_counter() - start_time)

    held_exc, _, _, err = _evaluate_split(
        priority_fn, heldout_streams, "weibull_10k_heldout"
    )
    if err is not None:
        return _fail_result(err, time.perf_counter() - start_time)

    return _summarize_results(
        train_exc,
        held_exc,
        train_slacks,
        train_full,
        time.perf_counter() - start_time,
    )
