# Copyright 2026 local-alphaevolve contributors
# Adapted in part from Google DeepMind's AlphaEvolve
# (Copyright 2026 Google LLC).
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

"""Evaluator for the First Autocorrelation Inequality (C1) benchmark."""

import importlib.util
import pathlib
import time
from typing import Any

import numpy as np
import numpy.typing as npt

MIN_SEQUENCE_LENGTH = 500
MAX_SEQUENCE_LENGTH = 50000
PRIOR_SOTA_C1 = 1.50973
ALPHAEVOLVE_SOTA_C1 = 1.5053

FloatArray = npt.NDArray[np.float64]


def _fail_result(
    message: str,
    elapsed_s: float,
) -> dict[str, Any]:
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


def _load_constructor(program_path: pathlib.Path) -> Any:
    """Dynamically loads ``construct_step_function`` from a candidate file."""
    spec = importlib.util.spec_from_file_location(
        "candidate_first_autocorrelation",
        program_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    constructor = getattr(module, "construct_step_function", None)
    if not callable(constructor):
        raise RuntimeError(
            "Candidate program must define construct_step_function()."
        )
    return constructor


def _compute_autoconvolution(sequence: FloatArray) -> FloatArray:
    """Computes the discrete autoconvolution of a 1D non-negative sequence."""
    num_steps = sequence.size
    if num_steps <= 4096:
        return np.convolve(sequence, sequence)
    fft_size = 1 << (2 * num_steps - 1).bit_length()
    spectrum = np.fft.rfft(sequence, n=fft_size)
    conv = np.fft.irfft(spectrum * spectrum, n=fft_size)
    return np.asarray(conv[: 2 * num_steps - 1], dtype=np.float64)


def _validate_sequence(raw_output: Any) -> tuple[FloatArray | None, str | None]:
    """Validates candidate output as a 1D finite non-negative step array."""
    try:
        array = np.asarray(raw_output, dtype=np.float64)
    except (TypeError, ValueError) as error:
        return None, f"Output could not be converted to float64 array: {error}"
    if array.ndim != 1:
        return None, f"Expected a 1D array, got shape {array.shape}."
    if array.size < MIN_SEQUENCE_LENGTH:
        return (
            None,
            f"Sequence length {array.size} is below minimum "
            f"{MIN_SEQUENCE_LENGTH}.",
        )
    if array.size > MAX_SEQUENCE_LENGTH:
        return (
            None,
            f"Sequence length {array.size} exceeds maximum "
            f"{MAX_SEQUENCE_LENGTH}.",
        )
    if not np.isfinite(array).all():
        return None, "Sequence contains NaN or infinite values."
    min_value = float(np.min(array))
    if min_value < -1e-9:
        return (
            None,
            f"Sequence must be non-negative; found minimum {min_value:.6g}.",
        )
    cleaned = np.clip(array, 0.0, 10.0)
    total = float(np.sum(cleaned))
    if total * total < 0.01:
        return (
            None,
            f"Squared sequence sum {total * total:.6g} is below 0.01.",
        )
    return cleaned, None


def _score_sequence(
    sequence: FloatArray,
    elapsed: float,
) -> dict[str, Any]:
    """Computes C1 score, metrics, features, and diagnostics for a sequence."""
    conv = _compute_autoconvolution(sequence)
    peak_idx = int(np.argmax(conv))
    peak_val = float(conv[peak_idx])
    total = float(np.sum(sequence))
    c1_bound = 2.0 * sequence.size * peak_val / (total * total)
    score = -c1_bound
    support_fraction = float(np.mean(sequence > 0.01 * float(np.max(sequence))))
    norm = float(np.linalg.norm(sequence))
    asymmetry = (
        float(np.linalg.norm(sequence - sequence[::-1]) / norm)
        if norm > 0.0
        else 0.0
    )
    near_peak = int(np.sum(conv >= 0.99 * peak_val))
    peak_pos = peak_idx / max(conv.size - 1, 1)
    diagnostics = (
        f"n={sequence.size}, C1_bound={c1_bound:.6f} (score={score:.6f}; "
        f"prior SOTA={PRIOR_SOTA_C1:.5f}, "
        f"AlphaEvolve={ALPHAEVOLVE_SOTA_C1:.4f}, "
        f"excess_over_AE={c1_bound - ALPHAEVOLVE_SOTA_C1:+.5f}). "
        f"Peak lag={peak_pos:.3f}, near-peak lags={near_peak}. "
        f"Support={support_fraction:.3f}, asymmetry={asymmetry:.3f}, "
        f"runtime={elapsed:.3f}s."
    )
    return {
        "passed": True,
        "score": float(score),
        "metrics": {
            "neg_c1": float(score),
            "gap_to_sota": float(score - (-ALPHAEVOLVE_SOTA_C1)),
            "neg_runtime_s": -float(elapsed),
        },
        "features": {
            "support_fraction": support_fraction,
            "asymmetry": asymmetry,
        },
        "diagnostics": diagnostics,
        "error": None,
        "runtime_seconds": float(elapsed),
    }


def evaluate(program_path: str) -> dict[str, Any]:
    """Evaluates a candidate step-function constructor for C1.

    Args:
      program_path: Path to the candidate Python script.

    Returns:
      Evaluation dictionary with ``passed``, ``score`` (``-C1``, higher is
      better), higher-is-better ``metrics``, MAP-Elites ``features``, and
      actionable ``diagnostics``.
    """
    start_time = time.perf_counter()
    try:
        constructor = _load_constructor(pathlib.Path(program_path))
        raw_output = constructor()
    except Exception as error:  # noqa: BLE001 - isolates candidate errors.
        elapsed = time.perf_counter() - start_time
        return _fail_result(
            f"Candidate execution failed: {type(error).__name__}: {error}",
            elapsed,
        )

    sequence, err = _validate_sequence(raw_output)
    elapsed = time.perf_counter() - start_time
    if err is not None or sequence is None:
        return _fail_result(err or "Invalid sequence output.", elapsed)
    return _score_sequence(sequence, elapsed)
