# Copyright 2026 Local AlphaEvolve Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Base interfaces and shared helpers for pluggable LLM mutation engines."""

import abc
from collections.abc import Mapping
import dataclasses
import random
from typing import Any

from local_alphaevolve import models
from local_alphaevolve import patching


@dataclasses.dataclass(frozen=True)
class RoutingContext:
    """Runtime search state passed to adaptive LLM routers before generation.

    Attributes:
      iteration: One-based evolutionary iteration index.
      stagnant_iterations: Consecutive iterations without a new global best.
      recent_failure_streak: Consecutive iterations ending in an error or
        failed evaluation.
      island_id: Zero-based island index targeted by the current step.
    """

    iteration: int = 0
    stagnant_iterations: int = 0
    recent_failure_streak: int = 0
    island_id: int = 0

    def to_dict(self) -> dict[str, int]:
        """Serializes this routing context into a JSON-safe dictionary.

        Returns:
          Dictionary containing integer routing fields.
        """
        return {
            "iteration": int(self.iteration),
            "stagnant_iterations": int(self.stagnant_iterations),
            "recent_failure_streak": int(self.recent_failure_streak),
            "island_id": int(self.island_id),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RoutingContext":
        """Reconstructs a RoutingContext from a serialized mapping.

        Args:
          data: Mapping previously returned by ``to_dict()``.

        Returns:
          Restored ``RoutingContext`` instance.
        """
        return cls(
            iteration=int(data.get("iteration", 0)),
            stagnant_iterations=int(data.get("stagnant_iterations", 0)),
            recent_failure_streak=int(data.get("recent_failure_streak", 0)),
            island_id=int(data.get("island_id", 0)),
        )


PURE_MUTATOR_SYSTEM_PROMPT = (
    "You are a pure stateless code mutator inside an automated evolutionary "
    "optimization loop.\n"
    "All required problem context, prior programs, metrics, and diagnostics "
    "are provided in the user message.\n"
    "Hard rules:\n"
    "- Never call tools, MCP servers, shell commands, web searches, or file "
    "operations.\n"
    "- Never inspect or modify files on disk.\n"
    "- Propose concrete, syntactically valid improvements targeting the "
    "evaluation objective and diagnostics.\n"
    "- Emit ONLY the requested response format (exact SEARCH/REPLACE blocks "
    "or the requested JSON object) with a brief rationale."
)

MUTATION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "diff": {"type": "string"},
        "replacement_block": {"type": ["string", "null"]},
    },
    "required": ["rationale", "diff", "replacement_block"],
    "additionalProperties": False,
}

RATE_LIMIT_PATTERNS: tuple[str, ...] = (
    "429",
    "rate limit",
    "rate_limit",
    "ratelimit",
    "quota",
    "too many requests",
    "overloaded",
    "temporarily unavailable",
    "resource exhausted",
    "capacity",
)

TRANSIENT_ERROR_PATTERNS: tuple[str, ...] = (
    "timeout",
    "timed out",
    "connection reset",
    "connection refused",
    "connection aborted",
    "500",
    "502",
    "503",
    "504",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "temporary failure",
    "network error",
    "econnreset",
    "try again",
)


def is_rate_limit_message(message: str) -> bool:
    """Checks whether an error message indicates rate limiting or quota limits.

    Args:
      message: Combined error or stderr text from a backend call.

    Returns:
      True if any rate-limit or quota pattern matches case-insensitively.
    """
    lowered = message.lower()
    return any(pattern in lowered for pattern in RATE_LIMIT_PATTERNS)


def is_transient_error_message(message: str) -> bool:
    """Checks whether an error message indicates a retryable transient failure.

    Args:
      message: Combined error or stderr text from a backend call.

    Returns:
      True if a rate-limit or transient network/server pattern matches.
    """
    if is_rate_limit_message(message):
        return True
    lowered = message.lower()
    return any(pattern in lowered for pattern in TRANSIENT_ERROR_PATTERNS)


def compute_backoff_delay(
    attempt: int,
    base_delay_seconds: float,
    max_delay_seconds: float,
    rng: random.Random | None = None,
) -> float:
    """Computes exponential backoff delay with bounded random jitter.

    Args:
      attempt: Zero-based retry attempt number (must be non-negative).
      base_delay_seconds: Base delay before exponential scaling, in seconds.
      max_delay_seconds: Upper bound on the unjittered backoff, in seconds.
      rng: Optional seeded random generator for deterministic jitter.

    Returns:
      Delay duration in seconds.
    """
    if base_delay_seconds <= 0.0 or max_delay_seconds <= 0.0:
        return 0.0
    raw_delay = base_delay_seconds * (2**attempt)
    capped_delay = min(raw_delay, max_delay_seconds)
    generator = rng if rng is not None else random.Random(attempt)
    jitter = generator.uniform(0.0, 0.25 * capped_delay)
    return min(capped_delay + jitter, max_delay_seconds)


def build_mutation_payload(
    raw_text: str,
    engine_name: str,
    model_name: str,
    latency_seconds: float,
    metadata: Mapping[str, Any] | None = None,
) -> models.MutationPayload:
    """Parses raw model output text into a structured MutationPayload.

    Args:
      raw_text: Unwrapped text or JSON mutation output from the LLM backend.
      engine_name: Identifier of the engine that produced the response.
      model_name: Configured model identifier, if any.
      latency_seconds: End-to-end request latency in seconds.
      metadata: Optional backend metadata dictionary.

    Returns:
      A populated MutationPayload with parsed rationale, diff, and optional
      replacement block.
    """
    rationale, diff_text, replacement_block = patching.parse_mutation_text(
        raw_text
    )
    return models.MutationPayload(
        raw_text=raw_text,
        rationale=rationale,
        diff_text=diff_text,
        replacement_block=replacement_block,
        engine_name=engine_name,
        model_name=model_name,
        latency_seconds=latency_seconds,
        metadata=dict(metadata) if metadata is not None else {},
    )


class LLMEngine(abc.ABC):
    """Abstract base interface for pluggable LLM mutation engines."""

    @property
    def name(self) -> str:
        """The unique human-readable name of this LLM engine."""
        return type(self).__name__

    @abc.abstractmethod
    def generate(
        self,
        prompt: str,
        use_json_schema: bool = False,
    ) -> models.MutationPayload:
        """Generates a code mutation payload from a diagnostic prompt.

        Args:
          prompt: The full text prompt instructing the LLM to propose a
            mutation.
          use_json_schema: Whether to request structured JSON schema output.

        Returns:
          A MutationPayload containing the raw output and parsed mutation
          fields.

        Raises:
          exceptions.RateLimitError: If rate limits persist across retries.
          exceptions.LLMBackendError: If the backend fails unrecoverably.
        """

    def set_routing_context(
        self,
        context: RoutingContext | None,
    ) -> None:
        """Supplies search-state context before the next ``generate()`` call.

        Args:
          context: Current iteration and stagnation context, or None to reset.
        """
        del context  # Unused in stateless single engines.

    def record_outcome(self, engine_name: str, reward: float) -> None:
        """Records an evaluation reward for adaptive engine selection.

        Args:
          engine_name: Name of the engine that generated the candidate.
          reward: Scalar reward signal (higher is better).
        """
        del engine_name, reward  # Unused in stateless single engines.

    def to_state(self) -> dict[str, Any]:
        """Serializes engine state for exact checkpoint resumption.

        Returns:
          A JSON-serializable state dictionary.
        """
        return {}

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restores previously checkpointed engine state.

        Args:
          state: State dictionary previously returned by ``to_state()``.
        """
        del state  # Unused in stateless single engines.
