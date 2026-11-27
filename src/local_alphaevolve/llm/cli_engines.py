# Copyright 2026 Local AlphaEvolve Contributors.
# SPDX-License-Identifier: Apache-2.0
"""CLI-first LLM mutation engines (agy, claude, codex) with strict isolation."""

import abc
from collections.abc import Iterator, Mapping, Sequence
import contextlib
import dataclasses
import json
import logging
import os
import pathlib
import random
import signal
import subprocess
import tempfile
import time
from typing import Any

from local_alphaevolve import config
from local_alphaevolve import exceptions
from local_alphaevolve import models
from local_alphaevolve.llm import base

_LOGGER = logging.getLogger(__name__)
_STDLIB_SUBPROCESS_RUN = subprocess.run

_TEXT_ENVELOPE_KEYS: tuple[str, ...] = (
    "result",
    "response",
    "text",
    "content",
    "output",
    "message",
)
_FINAL_NDJSON_TYPES: frozenset[str] = frozenset(
    {
        "result",
        "response",
        "final",
        "assistant",
        "message",
        "item.completed",
        "turn.completed",
    }
)
_STRIPPED_ENV_KEYS: frozenset[str] = frozenset(
    {
        "CLAUDECODE",
        "CLAUDE_CODE_ENTRYPOINT",
        "CLAUDE_CODE_SESSION_ID",
        "CLAUDE_CODE_SSE_PORT",
        "CLAUDE_CODE_CHILD_SESSION",
        "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS",
        "AGY_REQUIRE_AUTHENTICATED_UI_BOOTSTRAP",
        "CODEX_THREAD_ID",
        "CODEX_SANDBOX",
        "CODEX_SANDBOX_NETWORK_DISABLED",
        "CODEX_CI",
        "CODEX_MANAGED_BY_NPM",
    }
)
_STRIPPED_ENV_PREFIXES: tuple[str, ...] = (
    "CLAUDE_CODE_",
    "ANTIGRAVITY_",
    "CODEX_SANDBOX",
)
_PRESERVED_ENV_KEYS: frozenset[str] = frozenset({"ANTIGRAVITY_APP_DATA_DIR"})
_CLAUDE_DISALLOWED_TOOLS = (
    "Bash,Edit,Write,Read,Glob,Grep,WebFetch,WebSearch,NotebookEdit,Task,Agent"
)


@dataclasses.dataclass(frozen=True)
class _AttemptSpec:
    """Per-attempt command, environment, stdin, and output-file settings."""

    command: list[str]
    stdin_text: str | None = None
    extra_env: Mapping[str, str] | None = None
    output_file: pathlib.Path | None = None


def _should_strip_env_key(key: str) -> bool:
    """Returns whether an env key belongs to a parent agent session."""
    if key in _PRESERVED_ENV_KEYS:
        return False
    if key in _STRIPPED_ENV_KEYS:
        return True
    return key.startswith(_STRIPPED_ENV_PREFIXES)


def build_sanitized_env(
    extra_env: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Builds a subprocess environment stripped of nested-agent session vars.

    Removes Claude Code, Antigravity, and Codex parent-session environment
    variables while preserving user auth, proxy/CA configuration, ``HOME``,
    ``PATH``, and ``ANTIGRAVITY_APP_DATA_DIR``.

    Args:
      extra_env: Optional key-value overrides applied after sanitization.
      base_env: Source environment mapping; defaults to ``os.environ``.

    Returns:
      Sanitized environment dictionary suitable for ``subprocess``.
    """
    source = os.environ if base_env is None else base_env
    sanitized = {
        key: value
        for key, value in source.items()
        if not _should_strip_env_key(key)
    }
    if extra_env is not None:
        sanitized.update(extra_env)
    return sanitized


_build_sanitized_env = build_sanitized_env


def _map_claude_effort(effort: str) -> str:
    """Maps generic effort tiers to Claude Code ``--effort`` values."""
    normalized = effort.strip().lower()
    if normalized == "xhigh":
        return "max"
    if normalized == "minimal":
        return "low"
    return normalized


def _map_codex_effort(effort: str) -> str:
    """Maps generic effort tiers to Codex ``model_reasoning_effort`` values."""
    normalized = effort.strip().lower()
    if normalized == "max":
        return "xhigh"
    return normalized


def _is_structured_mutation_dict(payload: Mapping[str, Any]) -> bool:
    """Returns whether a JSON object already represents a mutation payload."""
    if "rationale" not in payload:
        return False
    return any(key in payload for key in ("diff", "replacement_block", "code"))


def _extract_from_content_list(items: Sequence[Any]) -> str | None:
    """Extracts concatenated text from a list of content blocks."""
    parts: list[str] = []
    for item in items:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, Mapping):
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)
            else:
                nested = item.get("content")
                if isinstance(nested, str):
                    parts.append(nested)
    joined = "\n".join(part for part in parts if part)
    return joined if joined else None


def _unwrap_envelope_field(
    key: str,
    value: Any,
    metadata: dict[str, Any],
) -> tuple[str | None, dict[str, Any]]:
    """Extracts response text from one named JSON envelope field."""
    if isinstance(value, str):
        metadata["envelope_format"] = "json"
        metadata["envelope_key"] = key
        return value, metadata
    if isinstance(value, Mapping):
        nested_text, nested_meta = _unwrap_json_object(value)
        if nested_text is not None:
            metadata.update(nested_meta)
            return nested_text, metadata
    if isinstance(value, list):
        joined = _extract_from_content_list(value)
        if joined is not None:
            metadata["envelope_format"] = "json"
            metadata["envelope_key"] = key
            return joined, metadata
    return None, metadata


def _unwrap_json_object(
    obj: Mapping[str, Any],
) -> tuple[str | None, dict[str, Any]]:
    """Extracts response text and envelope metadata from one JSON object."""
    metadata = {
        key: value
        for key, value in obj.items()
        if key not in _TEXT_ENVELOPE_KEYS
        and key not in ("structured_output", "item")
    }
    if _is_structured_mutation_dict(obj):
        return json.dumps(obj), {
            "envelope_format": "structured_json",
            "raw_envelope": dict(obj),
        }

    structured = obj.get("structured_output")
    if isinstance(structured, Mapping):
        metadata["envelope_format"] = "structured_output"
        return json.dumps(structured), metadata
    if isinstance(structured, str) and structured.strip():
        metadata["envelope_format"] = "structured_output"
        return structured, metadata

    nested_item = obj.get("item")
    if isinstance(nested_item, Mapping):
        nested_text, nested_meta = _unwrap_json_object(nested_item)
        if nested_text is not None:
            metadata.update(nested_meta)
            return nested_text, metadata

    for key in _TEXT_ENVELOPE_KEYS:
        if key in obj and obj[key] is not None:
            text, updated_meta = _unwrap_envelope_field(key, obj[key], metadata)
            if text is not None:
                return text, updated_meta
    return None, metadata


def _parse_ndjson_events(stdout: str) -> list[dict[str, Any]]:
    """Parses line-delimited JSON objects from stdout."""
    events: list[dict[str, Any]] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            return []
        if not isinstance(parsed, dict):
            return []
        events.append(parsed)
    return events


def _unwrap_ndjson_events(
    events: Sequence[Mapping[str, Any]],
) -> tuple[str | None, dict[str, Any]]:
    """Extracts the final result text from an NDJSON event stream."""
    for event in reversed(events):
        event_type = str(event.get("type", "")).lower()
        if event_type in _FINAL_NDJSON_TYPES or "result" in event:
            text, meta = _unwrap_json_object(event)
            if text is not None:
                meta["envelope_format"] = "ndjson"
                meta["ndjson_event_count"] = len(events)
                return text, meta

    delta_parts: list[str] = []
    last_meta: dict[str, Any] = {}
    for event in events:
        text, meta = _unwrap_json_object(event)
        if text is not None:
            delta_parts.append(text)
            last_meta = meta
    if delta_parts:
        last_meta["envelope_format"] = "ndjson"
        last_meta["ndjson_event_count"] = len(events)
        return "".join(delta_parts), last_meta
    return None, {}


def extract_cli_response_text(stdout: str) -> tuple[str, dict[str, Any]]:
    """Unwraps response text from CLI JSON, NDJSON, or plain-text stdout.

    Handles single JSON envelopes (such as ``agy --output-format json`` and
    ``claude --output-format json``), NDJSON streams (such as ``codex exec
    --json``), structured mutation JSON objects, and plain-text fallbacks.

    Args:
      stdout: Raw standard output string captured from the CLI subprocess.

    Returns:
      A tuple ``(response_text, metadata)`` containing the extracted model
      output text and a dictionary of parsed envelope metadata.
    """
    stripped = stdout.strip()
    if not stripped:
        return "", {"envelope_format": "empty"}

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict):
        text, metadata = _unwrap_json_object(parsed)
        if text is not None:
            return text, metadata
        return stripped, {"envelope_format": "json_fallback"}
    if isinstance(parsed, list):
        dict_events = [item for item in parsed if isinstance(item, dict)]
        if dict_events:
            text, metadata = _unwrap_ndjson_events(dict_events)
            if text is not None:
                return text, metadata

    ndjson_events = _parse_ndjson_events(stripped)
    if ndjson_events:
        text, metadata = _unwrap_ndjson_events(ndjson_events)
        if text is not None:
            return text, metadata

    return stripped, {"envelope_format": "plain_text"}


def _restore_tree_writable(root: pathlib.Path) -> None:
    """Restores owner write permissions on a temp directory before cleanup."""
    try:
        os.chmod(root, 0o700)
    except OSError:
        return
    for dirpath, dirnames, filenames in os.walk(root):
        current = pathlib.Path(dirpath)
        for dirname in dirnames:
            with contextlib.suppress(OSError):
                os.chmod(current / dirname, 0o700)
        for filename in filenames:
            target = current / filename
            if target.is_symlink():
                continue
            with contextlib.suppress(OSError):
                os.chmod(target, 0o600)


@contextlib.contextmanager
def _isolated_cli_workspace() -> Iterator[tuple[pathlib.Path, pathlib.Path]]:
    """Creates an empty read-only ``cwd`` and a sibling writable helper dir.

    Yields:
      A tuple ``(cwd_path, helper_dir)`` where ``cwd_path`` is empty and
      chmod ``0o555``, and ``helper_dir`` is a sibling ``0o700`` directory
      for ephemeral CLI config/schema/log files.
    """
    with tempfile.TemporaryDirectory(prefix="local_alphaevolve_cli_") as root:
        root_path = pathlib.Path(root)
        cwd_path = root_path / "cwd"
        helper_dir = root_path / "helper"
        cwd_path.mkdir(mode=0o700)
        helper_dir.mkdir(mode=0o700)
        with contextlib.suppress(OSError):
            os.chmod(cwd_path, 0o555)
        try:
            yield cwd_path, helper_dir
        finally:
            _restore_tree_writable(cwd_path)
            _restore_tree_writable(helper_dir)


def _terminate_process_group(pid: int) -> None:
    """Sends SIGTERM then SIGKILL to a subprocess process group."""
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGTERM)
    time.sleep(0.5)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)


def _run_with_process_group(
    command: Sequence[str],
    cwd: pathlib.Path,
    timeout_seconds: int,
    env: Mapping[str, str] | None = None,
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Runs a command in its own process group with clean timeout teardown."""
    process_env = dict(env) if env is not None else None
    if subprocess.run is not _STDLIB_SUBPROCESS_RUN:
        return subprocess.run(
            list(command),
            cwd=str(cwd),
            env=process_env,
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
            start_new_session=True,
        )

    process = subprocess.Popen(
        list(command),
        cwd=str(cwd),
        env=process_env,
        stdin=subprocess.PIPE if stdin_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(
            input=stdin_text,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        _terminate_process_group(process.pid)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.communicate(timeout=2.0)
        raise
    return subprocess.CompletedProcess(
        args=list(command),
        returncode=process.returncode,
        stdout=stdout,
        stderr=stderr,
    )


def _render_command_template(
    template: Sequence[str],
    executable: str,
    prompt: str,
    model: str | None,
    effort: str | None,
    timeout_seconds: int,
    json_schema: str,
    extra_args: Sequence[str],
) -> list[str]:
    """Renders a user-configured CLI command template with placeholders."""
    replacements = {
        "{executable}": executable,
        "{prompt}": prompt,
        "{model}": model or "",
        "{effort}": effort or "",
        "{timeout}": str(timeout_seconds),
        "{json_schema}": json_schema,
    }
    rendered: list[str] = []
    for token in template:
        updated = token
        for placeholder, value in replacements.items():
            if placeholder in updated:
                updated = updated.replace(placeholder, value)
        rendered.append(updated)
    if extra_args:
        rendered.extend(extra_args)
    return rendered


def _prepare_ephemeral_codex_home(helper_dir: pathlib.Path) -> pathlib.Path:
    """Creates an isolated CODEX_HOME with zero MCPs and symlinked auth."""
    codex_home = helper_dir / "codex_home"
    codex_home.mkdir(mode=0o700, exist_ok=True)
    config_file = codex_home / "config.toml"
    config_file.write_text(
        "# Ephemeral isolated Codex config (no global MCP servers)\n",
        encoding="utf-8",
    )
    real_auth = pathlib.Path.home() / ".codex" / "auth.json"
    auth_link = codex_home / "auth.json"
    if real_auth.exists() and not auth_link.exists():
        with contextlib.suppress(OSError):
            auth_link.symlink_to(real_auth)
    return codex_home


class BaseCLIEngine(base.LLMEngine):
    """Shared base engine for CLI-backed LLM mutators with process isolation.

    Runs every CLI invocation in a freshly created read-only temporary working
    directory, strips parent-agent session environment variables when
    ``isolate_harness`` is enabled, isolates child processes in their own
    process group, retries transient failures and rate limits with exponential
    backoff, and unwraps flexible JSON/NDJSON/text envelopes.
    """

    def __init__(
        self,
        backend_config: config.LLMBackendConfig,
        default_executable: str,
        seed: int = 42,
    ) -> None:
        """Initializes the CLI engine.

        Args:
          backend_config: Backend configuration settings.
          default_executable: Default CLI binary name when not overridden.
          seed: Random seed used for retry backoff jitter.
        """
        self._config = backend_config
        self._default_executable = default_executable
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
    def executable(self) -> str:
        """The CLI binary path or command name."""
        if self._config.executable is not None:
            return self._config.executable
        return self._default_executable

    @property
    def system_prompt(self) -> str:
        """The active pure-mutator system prompt."""
        if self._config.system_prompt is not None:
            return self._config.system_prompt
        return base.PURE_MUTATOR_SYSTEM_PROMPT

    @abc.abstractmethod
    def build_command(
        self,
        prompt: str,
        use_json_schema: bool = False,
        helper_dir: pathlib.Path | None = None,
    ) -> list[str]:
        """Constructs the exact CLI argument list for a prompt.

        Args:
          prompt: Diagnostic mutation prompt passed to the CLI.
          use_json_schema: Whether to enforce structured JSON schema output.
          helper_dir: Optional writable sibling directory for ephemeral CLI
            config, schema, or log files.

        Returns:
          Command argv list ready for subprocess execution.
        """

    def _prepare_attempt(
        self,
        prompt: str,
        use_json_schema: bool,
        helper_dir: pathlib.Path,
    ) -> _AttemptSpec:
        """Builds command, stdin, env overrides, and output file for one try."""
        command = self.build_command(
            prompt,
            use_json_schema=use_json_schema,
            helper_dir=helper_dir,
        )
        return _AttemptSpec(command=command)

    def _sleep_before_retry(self, attempt: int, reason: str) -> None:
        """Logs a retry warning and sleeps for the computed backoff delay."""
        delay = base.compute_backoff_delay(
            attempt=attempt,
            base_delay_seconds=self._config.retry_base_delay_seconds,
            max_delay_seconds=self._config.retry_max_delay_seconds,
            rng=self._rng,
        )
        _LOGGER.warning(
            "CLI engine %s retry %d/%d after %.2fs (%s)",
            self.name,
            attempt + 1,
            self._config.max_retries,
            delay,
            reason,
        )
        if delay > 0.0:
            time.sleep(delay)

    def _handle_nonzero_exit(
        self,
        completed: subprocess.CompletedProcess[str],
        attempt: int,
    ) -> None:
        """Raises or sleeps to retry after a non-zero CLI exit code."""
        combined = f"{completed.stderr}\n{completed.stdout}".strip()
        snippet = combined[:600]
        is_rate_limited = base.is_rate_limit_message(combined)
        is_transient = (
            is_rate_limited
            or completed.returncode < 0
            or base.is_transient_error_message(combined)
        )
        if is_transient and attempt < self._config.max_retries:
            self._sleep_before_retry(
                attempt, f"exit code {completed.returncode}"
            )
            return
        message = (
            f"CLI engine {self.name!r} failed with exit code "
            f"{completed.returncode}: {snippet}"
        )
        if is_rate_limited:
            raise exceptions.RateLimitError(message)
        raise exceptions.LLMBackendError(message)

    def _parse_completed_output(
        self,
        completed: subprocess.CompletedProcess[str],
        attempt: int,
        output_file: pathlib.Path | None = None,
    ) -> tuple[str, dict[str, Any]] | None:
        """Validates CLI output and unwraps stdout; returns None on retry."""
        if completed.returncode != 0:
            self._handle_nonzero_exit(completed, attempt)
            return None

        if output_file is not None and output_file.is_file():
            file_text = output_file.read_text(encoding="utf-8").strip()
            if file_text:
                return file_text, {"envelope_format": "output_last_message"}

        text, metadata = extract_cli_response_text(completed.stdout)
        if metadata.get("is_error") is True:
            error_msg = text or completed.stderr
            if base.is_rate_limit_message(error_msg):
                if attempt < self._config.max_retries:
                    self._sleep_before_retry(attempt, "envelope rate limit")
                    return None
                raise exceptions.RateLimitError(
                    f"CLI engine {self.name!r} rate limited: {error_msg[:400]}"
                )
        if not text.strip():
            if attempt < self._config.max_retries:
                self._sleep_before_retry(attempt, "empty stdout")
                return None
            raise exceptions.LLMBackendError(
                f"CLI engine {self.name!r} returned empty output"
            )
        return text, metadata

    def _build_env_for_attempt(
        self,
        extra_env: Mapping[str, str] | None,
    ) -> dict[str, str]:
        """Builds either a sanitized or inherited environment for a CLI call."""
        if self._config.isolate_harness:
            return build_sanitized_env(extra_env=extra_env)
        merged = dict(os.environ)
        if extra_env is not None:
            merged.update(extra_env)
        return merged

    def _execute_attempt(
        self,
        prompt: str,
        use_json_schema: bool,
        attempt: int,
    ) -> tuple[str, dict[str, Any]] | None:
        """Runs one isolated CLI attempt; returns None when retry is needed."""
        with _isolated_cli_workspace() as (temp_cwd, helper_dir):
            spec = self._prepare_attempt(prompt, use_json_schema, helper_dir)
            env = self._build_env_for_attempt(spec.extra_env)
            try:
                completed = _run_with_process_group(
                    command=spec.command,
                    cwd=temp_cwd,
                    timeout_seconds=self._config.timeout_seconds,
                    env=env,
                    stdin_text=spec.stdin_text,
                )
            except FileNotFoundError as error:
                raise exceptions.LLMBackendError(
                    f"CLI executable not found for {self.name!r}: "
                    f"{spec.command[0]!r}"
                ) from error
            except PermissionError as error:
                raise exceptions.LLMBackendError(
                    f"CLI executable not runnable for {self.name!r}: "
                    f"{spec.command[0]!r}"
                ) from error
            except subprocess.TimeoutExpired as error:
                if attempt < self._config.max_retries:
                    self._sleep_before_retry(
                        attempt,
                        f"timeout after {self._config.timeout_seconds}s",
                    )
                    return None
                raise exceptions.LLMBackendError(
                    f"CLI engine {self.name!r} timed out after "
                    f"{self._config.timeout_seconds}s"
                ) from error

            return self._parse_completed_output(
                completed,
                attempt,
                output_file=spec.output_file,
            )

    def generate(
        self,
        prompt: str,
        use_json_schema: bool = False,
    ) -> models.MutationPayload:
        """Executes the CLI in an isolated temp directory to generate a patch.

        Args:
          prompt: Diagnostic prompt describing the parent program and task.
          use_json_schema: Whether to request structured JSON schema output.

        Returns:
          Parsed MutationPayload containing the model's proposed edit.

        Raises:
          exceptions.RateLimitError: If rate limits persist across retries.
          exceptions.LLMBackendError: If the CLI fails or cannot be executed.
        """
        effective_schema = use_json_schema or self._config.use_json_schema
        start_time = time.monotonic()

        for attempt in range(self._config.max_retries + 1):
            outcome = self._execute_attempt(prompt, effective_schema, attempt)
            if outcome is not None:
                response_text, metadata = outcome
                latency = time.monotonic() - start_time
                metadata["attempts"] = attempt + 1
                return base.build_mutation_payload(
                    raw_text=response_text,
                    engine_name=self.name,
                    model_name=self._config.model or "",
                    latency_seconds=latency,
                    metadata=metadata,
                )

        raise exceptions.LLMBackendError(
            f"CLI engine {self.name!r} exhausted all retries"
        )


class AgyCLIEngine(BaseCLIEngine):
    """CLI mutator backed by the Antigravity ``agy`` CLI."""

    def __init__(
        self,
        backend_config: config.LLMBackendConfig,
        seed: int = 42,
    ) -> None:
        """Initializes the Antigravity CLI engine.

        Args:
          backend_config: Backend configuration settings.
          seed: Random seed used for retry backoff jitter.
        """
        super().__init__(
            backend_config=backend_config,
            default_executable="agy",
            seed=seed,
        )

    def build_command(
        self,
        prompt: str,
        use_json_schema: bool = False,
        helper_dir: pathlib.Path | None = None,
    ) -> list[str]:
        """Builds the ``agy`` CLI command with verified isolation flags.

        Args:
          prompt: Diagnostic mutation prompt.
          use_json_schema: Whether to append ``--json-schema``.
          helper_dir: Optional writable directory for per-attempt ``agy.log``.

        Returns:
          Command argument list for ``agy``.
        """
        effective_schema = use_json_schema or self._config.use_json_schema
        schema_str = json.dumps(base.MUTATION_JSON_SCHEMA)
        if self._config.command_template is not None:
            return _render_command_template(
                template=self._config.command_template,
                executable=self.executable,
                prompt=prompt,
                model=self._config.model,
                effort=self._config.effort,
                timeout_seconds=self._config.timeout_seconds,
                json_schema=schema_str if effective_schema else "",
                extra_args=self._config.extra_args,
            )

        command = [
            self.executable,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--disable-slash-commands",
        ]
        if self._config.isolate_harness:
            command.append("--sandbox")
        if self._config.model:
            command.extend(["--model", self._config.model])
        if self._config.effort:
            command.extend(["--effort", self._config.effort])
        if self._config.timeout_seconds > 0:
            command.extend(
                ["--print-timeout", f"{self._config.timeout_seconds}s"]
            )
        if effective_schema:
            command.extend(["--json-schema", schema_str])
        if helper_dir is not None:
            command.extend(["--log-file", str(helper_dir / "agy.log")])
        if self._config.extra_args:
            command.extend(self._config.extra_args)
        return command


def _claude_isolation_args(
    system_prompt: str,
    effective_schema: bool,
) -> list[str]:
    """Builds Claude Code CLI flags that strip tools, MCPs, hooks, and state."""
    flags = [
        "--system-prompt",
        system_prompt,
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--no-session-persistence",
    ]
    if effective_schema:
        flags.extend(
            ["--disallowedTools", _CLAUDE_DISALLOWED_TOOLS, "--max-turns", "2"]
        )
    else:
        flags.extend(["--tools", "", "--max-turns", "1"])
    return flags


def _codex_isolation_args(sys_file: str) -> list[str]:
    """Builds Codex CLI config overrides disabling tools and project docs."""
    return [
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        "features.shell_tool=false",
        "-c",
        'web_search="disabled"',
        "-c",
        f'model_instructions_file="{sys_file}"',
    ]


def _codex_helper_paths(
    helper_dir: pathlib.Path | None,
) -> tuple[str, str, str]:
    """Returns ``(system_file, schema_file, last_file)`` paths for Codex."""
    if helper_dir is None:
        return "system.txt", "schema.json", "last.txt"
    return (
        str(helper_dir / "system.txt"),
        str(helper_dir / "schema.json"),
        str(helper_dir / "last.txt"),
    )


class ClaudeCLIEngine(BaseCLIEngine):
    """CLI mutator backed by the Claude Code ``claude`` CLI."""

    def __init__(
        self,
        backend_config: config.LLMBackendConfig,
        seed: int = 42,
    ) -> None:
        """Initializes the Claude CLI engine.

        Args:
          backend_config: Backend configuration settings.
          seed: Random seed used for retry backoff jitter.
        """
        super().__init__(
            backend_config=backend_config,
            default_executable="claude",
            seed=seed,
        )

    def build_command(
        self,
        prompt: str,
        use_json_schema: bool = False,
        helper_dir: pathlib.Path | None = None,
    ) -> list[str]:
        """Builds the isolated ``claude`` CLI command or renders template.

        In default mode, the prompt is delivered over ``stdin`` while tools,
        MCP servers, hooks, project instructions, and session persistence are
        disabled when ``isolate_harness`` is enabled.

        Args:
          prompt: Diagnostic mutation prompt.
          use_json_schema: Whether to include ``--json-schema``.
          helper_dir: Unused for Claude CLI; retained for interface parity.

        Returns:
          Command argument list for ``claude``.
        """
        del helper_dir  # Unused.
        effective_schema = use_json_schema or self._config.use_json_schema
        schema_str = json.dumps(base.MUTATION_JSON_SCHEMA)
        if self._config.command_template is not None:
            return _render_command_template(
                template=self._config.command_template,
                executable=self.executable,
                prompt=prompt,
                model=self._config.model,
                effort=self._config.effort,
                timeout_seconds=self._config.timeout_seconds,
                json_schema=schema_str if effective_schema else "",
                extra_args=self._config.extra_args,
            )

        command = [self.executable, "-p", "--output-format", "json"]
        if self._config.isolate_harness:
            command.extend(
                _claude_isolation_args(self.system_prompt, effective_schema)
            )
        if self._config.model:
            command.extend(["--model", self._config.model])
        if self._config.effort:
            command.extend(
                ["--effort", _map_claude_effort(self._config.effort)]
            )
        if effective_schema:
            command.extend(["--json-schema", schema_str])
        if self._config.extra_args:
            command.extend(self._config.extra_args)
        return command

    def _prepare_attempt(
        self,
        prompt: str,
        use_json_schema: bool,
        helper_dir: pathlib.Path,
    ) -> _AttemptSpec:
        """Prepares command and stdin prompt delivery for Claude CLI."""
        command = self.build_command(
            prompt,
            use_json_schema=use_json_schema,
            helper_dir=helper_dir,
        )
        stdin_text = prompt if self._config.command_template is None else None
        return _AttemptSpec(command=command, stdin_text=stdin_text)


class CodexCLIEngine(BaseCLIEngine):
    """CLI mutator backed by the OpenAI ``codex`` CLI."""

    def __init__(
        self,
        backend_config: config.LLMBackendConfig,
        seed: int = 42,
    ) -> None:
        """Initializes the Codex CLI engine.

        Args:
          backend_config: Backend configuration settings.
          seed: Random seed used for retry backoff jitter.
        """
        super().__init__(
            backend_config=backend_config,
            default_executable="codex",
            seed=seed,
        )

    def build_command(
        self,
        prompt: str,
        use_json_schema: bool = False,
        helper_dir: pathlib.Path | None = None,
    ) -> list[str]:
        """Builds the isolated ``codex exec`` CLI command or renders template.

        Args:
          prompt: Diagnostic mutation prompt.
          use_json_schema: Whether structured JSON schema output is requested.
          helper_dir: Writable directory for ``system.txt``, ``schema.json``,
            and ``last.txt`` files.

        Returns:
          Command argument list for ``codex``.
        """
        effective_schema = use_json_schema or self._config.use_json_schema
        schema_str = json.dumps(base.MUTATION_JSON_SCHEMA)
        if self._config.command_template is not None:
            return _render_command_template(
                template=self._config.command_template,
                executable=self.executable,
                prompt=prompt,
                model=self._config.model,
                effort=self._config.effort,
                timeout_seconds=self._config.timeout_seconds,
                json_schema=schema_str if effective_schema else "",
                extra_args=self._config.extra_args,
            )

        sys_file, schema_file, last_file = _codex_helper_paths(helper_dir)
        command = [
            self.executable,
            "exec",
            "--skip-git-repo-check",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "--json",
        ]
        if self._config.isolate_harness:
            command.extend(_codex_isolation_args(sys_file))
        if self._config.model:
            command.extend(["--model", self._config.model])
        if self._config.effort:
            mapped = _map_codex_effort(self._config.effort)
            command.extend(["-c", f'model_reasoning_effort="{mapped}"'])
        if effective_schema:
            command.extend(["--output-schema", schema_file])
        command.extend(["--output-last-message", last_file])
        if self._config.extra_args:
            command.extend(self._config.extra_args)
        command.append("-")
        return command

    def _prepare_attempt(
        self,
        prompt: str,
        use_json_schema: bool,
        helper_dir: pathlib.Path,
    ) -> _AttemptSpec:
        """Writes isolated Codex helper files and sets ephemeral CODEX_HOME."""
        extra_env: dict[str, str] | None = None
        output_file: pathlib.Path | None = None
        if self._config.command_template is None:
            if self._config.isolate_harness:
                codex_home = _prepare_ephemeral_codex_home(helper_dir)
                extra_env = {"CODEX_HOME": str(codex_home)}
                (helper_dir / "system.txt").write_text(
                    self.system_prompt,
                    encoding="utf-8",
                )
            if use_json_schema or self._config.use_json_schema:
                (helper_dir / "schema.json").write_text(
                    json.dumps(base.MUTATION_JSON_SCHEMA),
                    encoding="utf-8",
                )
            output_file = helper_dir / "last.txt"

        command = self.build_command(
            prompt,
            use_json_schema=use_json_schema,
            helper_dir=helper_dir,
        )
        stdin_text = prompt if self._config.command_template is None else None
        return _AttemptSpec(
            command=command,
            stdin_text=stdin_text,
            extra_env=extra_env,
            output_file=output_file,
        )
