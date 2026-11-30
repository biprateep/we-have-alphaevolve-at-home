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

"""Core serializable data models for local-alphaevolve."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import math
from typing import Any

_NON_FINITE_STRINGS: Mapping[str, float] = {
    "inf": float("inf"),
    "+inf": float("inf"),
    "infinity": float("inf"),
    "+infinity": float("inf"),
    "-inf": float("-inf"),
    "-infinity": float("-inf"),
    "nan": float("nan"),
}


def encode_float(value: float) -> float | str:
    """Encodes a float into a JSON-safe number or non-finite sentinel string.

    Args:
      value: Floating-point number to encode.

    Returns:
      The finite float value, or one of ``"inf"``, ``"-inf"``, or ``"nan"``.
    """
    number = float(value)
    if math.isnan(number):
        return "nan"
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    return number


def decode_float(value: Any) -> float:
    """Decodes a JSON-safe float representation back into a Python float.

    Args:
      value: Numeric value or sentinel string such as ``"-inf"`` or ``"nan"``.

    Returns:
      The decoded floating-point value.

    Raises:
      ValueError: If the value cannot be interpreted as a float.
    """
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _NON_FINITE_STRINGS:
            return _NON_FINITE_STRINGS[normalized]
        return float(normalized)
    raise ValueError(f"Cannot decode float from value: {value!r}")


def sanitize_json_value(value: Any) -> Any:
    """Recursively converts nested structures into strict-JSON-safe values.

    Non-finite floats are converted via :func:`encode_float`.

    Args:
      value: Arbitrary JSON-like Python value.

    Returns:
      A copy safe to pass to ``json.dumps(..., allow_nan=False)``.
    """
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return encode_float(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(item) for item in value]
    return str(value)


def _encode_metrics(
    metrics: Mapping[str, float | bool],
) -> dict[str, float | bool | str]:
    """Encodes a metric mapping while preserving booleans and non-finite values.

    Args:
      metrics: Mapping of metric names to bool or float values.

    Returns:
      JSON-safe dictionary of encoded metric values.
    """
    encoded: dict[str, float | bool | str] = {}
    for key, val in metrics.items():
        if isinstance(val, bool):
            encoded[str(key)] = val
        else:
            encoded[str(key)] = encode_float(float(val))
    return encoded


def _decode_metrics(raw_metrics: Any) -> dict[str, float | bool]:
    """Decodes a serialized metrics mapping.

    Args:
      raw_metrics: Serialized mapping of metric names to values.

    Returns:
      Dictionary mapping metric names to booleans or floats.
    """
    if not isinstance(raw_metrics, Mapping):
        return {}
    decoded: dict[str, float | bool] = {}
    for key, val in raw_metrics.items():
        if isinstance(val, bool):
            decoded[str(key)] = val
        else:
            decoded[str(key)] = decode_float(val)
    return decoded


def _decode_features(raw_features: Any) -> dict[str, float]:
    """Decodes a serialized behavioral feature mapping.

    Args:
      raw_features: Serialized mapping of feature names to numeric values.

    Returns:
      Dictionary mapping feature names to floats.
    """
    if not isinstance(raw_features, Mapping):
        return {}
    return {str(key): decode_float(val) for key, val in raw_features.items()}


@dataclasses.dataclass
class EvalResult:
    """Outcome of evaluating a single candidate program.

    Attributes:
      passed: Whether the candidate passed correctness and validity checks.
      score: Primary scalar objective value to maximize.
      metrics: Additional named scalar or boolean evaluation metrics.
      diagnostics: Human- and LLM-readable feedback from evaluation.
      error: Optional error message if evaluation failed or timed out.
      features: Behavioral descriptors used for MAP-Elites diversity grids.
      runtime_seconds: Wall-clock evaluation duration in seconds.
    """

    passed: bool
    score: float
    metrics: dict[str, float | bool] = dataclasses.field(default_factory=dict)
    diagnostics: str = ""
    error: str | None = None
    features: dict[str, float] = dataclasses.field(default_factory=dict)
    runtime_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serializes this evaluation result into a JSON-safe dictionary.

        Returns:
          Dictionary representation safe for strict JSON serialization.
        """
        return {
            "passed": bool(self.passed),
            "score": encode_float(self.score),
            "metrics": _encode_metrics(self.metrics),
            "diagnostics": str(self.diagnostics),
            "error": None if self.error is None else str(self.error),
            "features": {
                str(k): encode_float(v) for k, v in self.features.items()
            },
            "runtime_seconds": encode_float(self.runtime_seconds),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvalResult:
        """Reconstructs an EvalResult from a serialized dictionary.

        Args:
          data: Mapping produced by :meth:`to_dict`.

        Returns:
          Deserialized :class:`EvalResult` instance.
        """
        error_raw = data.get("error")
        return cls(
            passed=bool(data.get("passed", False)),
            score=decode_float(data.get("score", float("-inf"))),
            metrics=_decode_metrics(data.get("metrics")),
            diagnostics=str(data.get("diagnostics", "")),
            error=None if error_raw is None else str(error_raw),
            features=_decode_features(data.get("features")),
            runtime_seconds=decode_float(data.get("runtime_seconds", 0.0)),
        )


@dataclasses.dataclass
class ProgramCandidate:
    """An evaluated program stored in the evolutionary archive.

    Attributes:
      program_id: Unique identifier for this candidate program.
      code: Full Python source code of the candidate program.
      eval_result: Evaluation result recorded for this candidate.
      parent_id: Program identifier of the parent, or None for the seed.
      island_id: Zero-based island index assigned to this candidate.
      generation: Evolutionary depth from the seed program (0 for seed).
      iteration: Controller iteration index that created this candidate.
      rationale: Mutation rationale supplied by the LLM backend.
      engine_name: Name of the LLM engine that generated this candidate.
      created_at: ISO-8601 UTC timestamp when the candidate was created.
      num_visits: Ancestor-propagated PUCT visit counter for tree search.
    """

    program_id: str
    code: str
    eval_result: EvalResult
    parent_id: str | None = None
    island_id: int = 0
    generation: int = 0
    iteration: int = 0
    rationale: str = ""
    engine_name: str = ""
    created_at: str = ""
    num_visits: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serializes this program candidate into a JSON-safe dictionary.

        Returns:
          Dictionary representation safe for strict JSON serialization.
        """
        return {
            "program_id": self.program_id,
            "code": self.code,
            "eval_result": self.eval_result.to_dict(),
            "parent_id": self.parent_id,
            "island_id": int(self.island_id),
            "generation": int(self.generation),
            "iteration": int(self.iteration),
            "rationale": self.rationale,
            "engine_name": self.engine_name,
            "created_at": self.created_at,
            "num_visits": int(self.num_visits),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProgramCandidate:
        """Reconstructs a ProgramCandidate from a serialized dictionary.

        Args:
          data: Mapping produced by :meth:`to_dict`.

        Returns:
          Deserialized :class:`ProgramCandidate` instance.
        """
        parent_raw = data.get("parent_id")
        return cls(
            program_id=str(data["program_id"]),
            code=str(data["code"]),
            eval_result=EvalResult.from_dict(data["eval_result"]),
            parent_id=None if parent_raw is None else str(parent_raw),
            island_id=int(data.get("island_id", 0)),
            generation=int(data.get("generation", 0)),
            iteration=int(data.get("iteration", 0)),
            rationale=str(data.get("rationale", "")),
            engine_name=str(data.get("engine_name", "")),
            created_at=str(data.get("created_at", "")),
            num_visits=int(data.get("num_visits", 0)),
        )


@dataclasses.dataclass
class MutationPayload:
    """Structured mutation proposal returned by an LLM engine.

    Attributes:
      raw_text: Raw textual response produced by the backend.
      rationale: Explanation of the proposed code change.
      diff_text: Extracted SEARCH/REPLACE diff text, if present.
      replacement_block: Full mutable-block replacement code, if present.
      engine_name: Identifier of the engine that produced the response.
      model_name: Model name reported or configured for the call.
      latency_seconds: Wall-clock duration of the LLM call in seconds.
      metadata: Arbitrary JSON-serializable backend telemetry metadata.
    """

    raw_text: str
    rationale: str = ""
    diff_text: str = ""
    replacement_block: str | None = None
    engine_name: str = ""
    model_name: str = ""
    latency_seconds: float = 0.0
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serializes this mutation payload into a JSON-safe dictionary.

        Returns:
          Dictionary representation safe for strict JSON serialization.
        """
        return {
            "raw_text": self.raw_text,
            "rationale": self.rationale,
            "diff_text": self.diff_text,
            "replacement_block": self.replacement_block,
            "engine_name": self.engine_name,
            "model_name": self.model_name,
            "latency_seconds": encode_float(self.latency_seconds),
            "metadata": sanitize_json_value(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MutationPayload:
        """Reconstructs a MutationPayload from a serialized dictionary.

        Args:
          data: Mapping produced by :meth:`to_dict`.

        Returns:
          Deserialized :class:`MutationPayload` instance.
        """
        replacement_raw = data.get("replacement_block")
        metadata_raw = data.get("metadata")
        metadata = (
            dict(metadata_raw) if isinstance(metadata_raw, Mapping) else {}
        )
        return cls(
            raw_text=str(data.get("raw_text", "")),
            rationale=str(data.get("rationale", "")),
            diff_text=str(data.get("diff_text", "")),
            replacement_block=(
                None if replacement_raw is None else str(replacement_raw)
            ),
            engine_name=str(data.get("engine_name", "")),
            model_name=str(data.get("model_name", "")),
            latency_seconds=decode_float(data.get("latency_seconds", 0.0)),
            metadata=metadata,
        )


@dataclasses.dataclass
class TraceRecord:
    """Immutable audit log entry for a single evolutionary step.

    Attributes:
      iteration: Controller iteration index (0 for initial seed evaluation).
      status: Outcome tag such as ``"seed"``, ``"accepted"``, ``"rejected"``,
        ``"eval_failed"``, ``"patch_error"``, ``"syntax_error"``, or
        ``"llm_error"``.
      parent_id: Parent program identifier, or None for the seed step.
      candidate_id: Candidate program identifier, or None if not created.
      island_id: Zero-based island index targeted by the step.
      engine_name: Name of the LLM engine invoked for the step.
      prompt: Prompt sent to the LLM engine.
      raw_response: Raw response returned by the LLM engine.
      rationale: Parsed mutation rationale.
      diff_applied: Unified diff summary of the applied mutation.
      eval_result: Evaluation result if the candidate was evaluated, else None.
      error: Error description if the step failed, else None.
      timestamp: ISO-8601 UTC timestamp for the record.
      latency_seconds: Wall-clock LLM generation latency in seconds.
    """

    iteration: int
    status: str
    parent_id: str | None
    candidate_id: str | None
    island_id: int
    engine_name: str
    prompt: str
    raw_response: str
    rationale: str
    diff_applied: str
    eval_result: EvalResult | None
    error: str | None
    timestamp: str
    latency_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serializes this trace record into a JSON-safe dictionary.

        Returns:
          Dictionary representation safe for strict JSON serialization.
        """
        return {
            "iteration": int(self.iteration),
            "status": self.status,
            "parent_id": self.parent_id,
            "candidate_id": self.candidate_id,
            "island_id": int(self.island_id),
            "engine_name": self.engine_name,
            "prompt": self.prompt,
            "raw_response": self.raw_response,
            "rationale": self.rationale,
            "diff_applied": self.diff_applied,
            "eval_result": (
                None if self.eval_result is None else self.eval_result.to_dict()
            ),
            "error": self.error,
            "timestamp": self.timestamp,
            "latency_seconds": encode_float(self.latency_seconds),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TraceRecord:
        """Reconstructs a TraceRecord from a serialized dictionary.

        Args:
          data: Mapping produced by :meth:`to_dict`.

        Returns:
          Deserialized :class:`TraceRecord` instance.
        """
        parent_raw = data.get("parent_id")
        candidate_raw = data.get("candidate_id")
        eval_raw = data.get("eval_result")
        error_raw = data.get("error")
        return cls(
            iteration=int(data["iteration"]),
            status=str(data["status"]),
            parent_id=None if parent_raw is None else str(parent_raw),
            candidate_id=(
                None if candidate_raw is None else str(candidate_raw)
            ),
            island_id=int(data.get("island_id", 0)),
            engine_name=str(data.get("engine_name", "")),
            prompt=str(data.get("prompt", "")),
            raw_response=str(data.get("raw_response", "")),
            rationale=str(data.get("rationale", "")),
            diff_applied=str(data.get("diff_applied", "")),
            eval_result=(
                None if eval_raw is None else EvalResult.from_dict(eval_raw)
            ),
            error=None if error_raw is None else str(error_raw),
            timestamp=str(data.get("timestamp", "")),
            latency_seconds=decode_float(data.get("latency_seconds", 0.0)),
        )
