# Copyright 2026 Local AlphaEvolve Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Lightweight stdlib HTTP client for OpenAI-compatible LLM endpoints."""

from collections.abc import Mapping
import json
import logging
import os
import random
import time
from typing import Any
import urllib.error
import urllib.request

from local_alphaevolve import config
from local_alphaevolve import exceptions
from local_alphaevolve import models
from local_alphaevolve.llm import base

_LOGGER = logging.getLogger(__name__)
_DEFAULT_API_BASE = "http://localhost:8000/v1"


def _build_endpoint_url(api_base: str | None) -> str:
    """Normalizes an OpenAI-compatible base URL to ``/chat/completions``."""
    base_url = (api_base or _DEFAULT_API_BASE).strip().rstrip("/")
    if not base_url:
        base_url = _DEFAULT_API_BASE
    if base_url.endswith("/chat/completions"):
        return base_url
    return f"{base_url}/chat/completions"


def _extract_choice_text(response_body: Mapping[str, Any]) -> str:
    """Extracts assistant text from an OpenAI chat completions response."""
    choices = response_body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise exceptions.LLMBackendError(
            "OpenAI-compatible response missing non-empty 'choices' field"
        )
    first = choices[0]
    if not isinstance(first, Mapping):
        raise exceptions.LLMBackendError(
            "OpenAI-compatible response 'choices[0]' is not an object"
        )
    message = first.get("message")
    if isinstance(message, Mapping):
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                item["text"]
                for item in content
                if isinstance(item, Mapping)
                and isinstance(item.get("text"), str)
            ]
            if parts:
                return "\n".join(parts)
    text = first.get("text")
    if isinstance(text, str):
        return text
    raise exceptions.LLMBackendError(
        "OpenAI-compatible response choice contained no text content"
    )


class OpenAICompatibleEngine(base.LLMEngine):
    """LLM mutator for local or remote OpenAI-compatible HTTP endpoints.

    Supports vLLM, Ollama, llama.cpp server, or any service implementing the
    ``POST /chat/completions`` API using only Python's standard library.
    """

    def __init__(
        self,
        backend_config: config.LLMBackendConfig,
        seed: int = 42,
    ) -> None:
        """Initializes the OpenAI-compatible HTTP engine.

        Args:
          backend_config: Backend configuration settings including ``api_base``
            and ``api_key_env``.
          seed: Random seed used for retry backoff jitter.
        """
        self._config = backend_config
        self._endpoint = _build_endpoint_url(backend_config.api_base)
        self._rng = random.Random(seed)

    @property
    def name(self) -> str:
        """The engine identifier."""
        if self._config.name:
            return self._config.name
        if self._config.model:
            return f"{self._config.backend}:{self._config.model}"
        return self._config.backend

    @property
    def endpoint(self) -> str:
        """The resolved chat completions endpoint URL."""
        return self._endpoint

    def _build_request(
        self,
        prompt: str,
        use_json_schema: bool,
    ) -> urllib.request.Request:
        """Builds an HTTP POST request for the chat completions endpoint."""
        system_prompt = (
            self._config.system_prompt
            if self._config.system_prompt is not None
            else base.PURE_MUTATOR_SYSTEM_PROMPT
        )
        body: dict[str, Any] = {
            "model": self._config.model or "default",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        if use_json_schema or self._config.use_json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "mutation_payload",
                    "strict": True,
                    "schema": base.MUTATION_JSON_SCHEMA,
                },
            }
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self._config.api_key_env, "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return urllib.request.Request(
            self._endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )

    def _sleep_before_retry(self, attempt: int, reason: str) -> None:
        """Logs a retry warning and sleeps with exponential backoff."""
        delay = base.compute_backoff_delay(
            attempt=attempt,
            base_delay_seconds=self._config.retry_base_delay_seconds,
            max_delay_seconds=self._config.retry_max_delay_seconds,
            rng=self._rng,
        )
        _LOGGER.warning(
            "OpenAI engine %s retry %d/%d after %.2fs (%s)",
            self.name,
            attempt + 1,
            self._config.max_retries,
            delay,
            reason,
        )
        if delay > 0.0:
            time.sleep(delay)

    def _handle_http_error(
        self,
        error: urllib.error.HTTPError,
        attempt: int,
    ) -> None:
        """Retries on HTTP 429/5xx or raises an appropriate backend error."""
        body_text = ""
        try:
            raw_bytes = error.read()
            body_text = raw_bytes.decode("utf-8", errors="replace")[:500]
        except OSError:
            body_text = str(error.reason)

        is_rate_limited = error.code == 429 or base.is_rate_limit_message(
            body_text
        )
        is_server_error = 500 <= error.code < 600
        if (
            is_rate_limited or is_server_error
        ) and attempt < self._config.max_retries:
            self._sleep_before_retry(attempt, f"HTTP {error.code}")
            return

        message = (
            f"OpenAI-compatible endpoint {self._endpoint!r} returned "
            f"HTTP {error.code}: {body_text}"
        )
        if is_rate_limited:
            raise exceptions.RateLimitError(message) from error
        raise exceptions.LLMBackendError(message) from error

    def _send_once(
        self,
        request: urllib.request.Request,
        attempt: int,
    ) -> Mapping[str, Any] | None:
        """Executes one HTTP request attempt; returns None when retrying."""
        try:
            with urllib.request.urlopen(
                request, timeout=self._config.timeout_seconds
            ) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as error:
            self._handle_http_error(error, attempt)
            return None
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            if attempt < self._config.max_retries:
                self._sleep_before_retry(attempt, str(error))
                return None
            raise exceptions.LLMBackendError(
                f"Failed to reach OpenAI-compatible endpoint "
                f"{self._endpoint!r}: {error}"
            ) from error

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as error:
            raise exceptions.LLMBackendError(
                f"Invalid JSON from endpoint {self._endpoint!r}: {error}"
            ) from error
        if not isinstance(parsed, dict):
            raise exceptions.LLMBackendError(
                f"Expected JSON object from endpoint {self._endpoint!r}"
            )
        return parsed

    def generate(
        self,
        prompt: str,
        use_json_schema: bool = False,
    ) -> models.MutationPayload:
        """Sends a chat completion request and parses the mutation payload.

        Args:
          prompt: Diagnostic prompt describing the parent program and task.
          use_json_schema: Whether to attach an OpenAI ``json_schema`` format.

        Returns:
          Parsed MutationPayload built from the assistant's reply.

        Raises:
          exceptions.RateLimitError: If HTTP 429 or quota errors persist.
          exceptions.LLMBackendError: If the request fails or returns invalid
            JSON.
        """
        request = self._build_request(prompt, use_json_schema=use_json_schema)
        start_time = time.monotonic()

        for attempt in range(self._config.max_retries + 1):
            parsed = self._send_once(request, attempt)
            if parsed is not None:
                text = _extract_choice_text(parsed)
                latency = time.monotonic() - start_time
                metadata: dict[str, Any] = {
                    "endpoint": self._endpoint,
                    "attempts": attempt + 1,
                }
                if "usage" in parsed:
                    metadata["usage"] = parsed["usage"]
                if "model" in parsed:
                    metadata["response_model"] = parsed["model"]
                return base.build_mutation_payload(
                    raw_text=text,
                    engine_name=self.name,
                    model_name=str(
                        parsed.get("model") or self._config.model or ""
                    ),
                    latency_seconds=latency,
                    metadata=metadata,
                )

        raise exceptions.LLMBackendError(
            f"OpenAI engine {self.name!r} exhausted all retries"
        )
