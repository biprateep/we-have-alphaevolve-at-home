# Copyright 2026 Local AlphaEvolve Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic mock LLM engine for unit tests and offline CI."""

from collections.abc import Mapping, Sequence
import time
from typing import Any

from local_alphaevolve import config
from local_alphaevolve import exceptions
from local_alphaevolve import models
from local_alphaevolve.llm import base

_DEFAULT_MOCK_RESPONSES: tuple[str, ...] = (
    '{"rationale": "Mock fallback mutation.", "diff": ""}',
)


class MockLLMEngine(base.LLMEngine):
    """Deterministic LLM engine that replays preconfigured responses.

    Attributes:
      call_index: Zero-based count of ``generate()`` calls served so far.
      recorded_prompts: Chronological list of prompts passed to ``generate()``.
    """

    def __init__(
        self,
        responses: Sequence[str] | None = None,
        name: str = "mock",
        cycle: bool = True,
        backend_config: config.LLMBackendConfig | None = None,
    ) -> None:
        """Initializes the deterministic mock engine.

        Args:
          responses: Ordered sequence of raw LLM response strings. When None,
            falls back to ``backend_config.mock_responses`` or a built-in
            placeholder response.
          name: Engine name reported in mutation payloads and traces.
          cycle: Whether to wrap around to the start once ``responses`` is
            exhausted.
          backend_config: Optional backend configuration providing default
            ``mock_responses`` and ``name``.
        """
        resolved_name = name
        if (
            resolved_name == "mock"
            and backend_config is not None
            and backend_config.name
        ):
            resolved_name = backend_config.name
        self._name = resolved_name
        self._cycle = cycle

        if responses is not None:
            source_responses = tuple(responses)
        elif backend_config is not None and backend_config.mock_responses:
            source_responses = tuple(backend_config.mock_responses)
        else:
            source_responses = _DEFAULT_MOCK_RESPONSES

        self._responses: tuple[str, ...] = source_responses
        self.call_index: int = 0
        self.recorded_prompts: list[str] = []

    @property
    def name(self) -> str:
        """The engine identifier."""
        return self._name

    def generate(
        self,
        prompt: str,
        use_json_schema: bool = False,
    ) -> models.MutationPayload:
        """Returns the next scripted response deterministically.

        Args:
          prompt: Diagnostic prompt recorded in ``recorded_prompts``.
          use_json_schema: Recorded in payload metadata for test assertions.

        Returns:
          Parsed MutationPayload for the selected mock response.

        Raises:
          exceptions.LLMBackendError: If ``responses`` is empty or exhausted
            when ``cycle`` is False.
        """
        if not self._responses:
            raise exceptions.LLMBackendError(
                f"MockLLMEngine {self._name!r} has no configured responses"
            )
        if not self._cycle and self.call_index >= len(self._responses):
            raise exceptions.LLMBackendError(
                f"MockLLMEngine {self._name!r} exhausted all "
                f"{len(self._responses)} responses"
            )

        start_time = time.monotonic()
        self.recorded_prompts.append(prompt)
        used_index = self.call_index
        response_index = used_index % len(self._responses)
        raw_text = self._responses[response_index]
        self.call_index += 1
        latency = time.monotonic() - start_time

        return base.build_mutation_payload(
            raw_text=raw_text,
            engine_name=self._name,
            model_name="mock",
            latency_seconds=latency,
            metadata={
                "call_index": used_index,
                "response_index": response_index,
                "use_json_schema": use_json_schema,
            },
        )

    def to_state(self) -> dict[str, Any]:
        """Serializes ``call_index`` for exact checkpoint resumption.

        Returns:
          State dictionary containing the current ``call_index``.
        """
        return {
            "type": "mock",
            "name": self._name,
            "call_index": self.call_index,
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restores ``call_index`` from a checkpoint state dictionary.

        Args:
          state: State dictionary previously created by ``to_state()``.
        """
        if "call_index" in state:
            self.call_index = int(state["call_index"])
