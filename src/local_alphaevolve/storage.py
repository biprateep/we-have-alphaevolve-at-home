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

"""Atomic persistent run storage for traces, checkpoints, and artifacts."""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
import pathlib
import tempfile
from typing import Any

from local_alphaevolve import config
from local_alphaevolve import exceptions
from local_alphaevolve import models


def _atomic_write_text(target_path: pathlib.Path, content: str) -> None:
    """Atomically writes UTF-8 text to ``target_path`` via temp file rename."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except OSError:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(
    target_path: pathlib.Path,
    payload: Mapping[str, Any],
) -> None:
    """Atomically writes a strict JSON mapping to ``target_path``."""
    sanitized = models.sanitize_json_value(dict(payload))
    serialized = (
        f"{json.dumps(sanitized, indent=2, sort_keys=True, allow_nan=False)}\n"
    )
    _atomic_write_text(target_path, serialized)


class RunStorage:
    """Persistent filesystem store for a single local-alphaevolve run.

    Manages ``trace.jsonl``, atomic ``checkpoint.json`` snapshots,
    ``best_program.py``, ``task_config.json``, and per-iteration call logs
    under ``llm_calls/``.

    Attributes:
      run_dir: Root directory for the run artifacts.
      trace_path: Path to the append-only ``trace.jsonl`` log.
      checkpoint_path: Path to the atomic ``checkpoint.json`` snapshot.
      best_program_path: Path to the current best ``best_program.py``.
      task_config_path: Path to the saved ``task_config.json`` snapshot.
      llm_calls_dir: Directory containing per-iteration LLM call logs.
    """

    def __init__(self, run_dir: pathlib.Path) -> None:
        """Initializes storage paths and creates required directories.

        Args:
          run_dir: Directory where run artifacts will be stored.
        """
        self.run_dir = pathlib.Path(run_dir)
        self.trace_path = self.run_dir / "trace.jsonl"
        self.checkpoint_path = self.run_dir / "checkpoint.json"
        self.best_program_path = self.run_dir / "best_program.py"
        self.task_config_path = self.run_dir / "task_config.json"
        self.llm_calls_dir = self.run_dir / "llm_calls"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.llm_calls_dir.mkdir(parents=True, exist_ok=True)

    def append_trace(self, record: models.TraceRecord) -> None:
        """Appends a single trace record to ``trace.jsonl``.

        Args:
          record: Trace record to serialize and append.
        """
        line = json.dumps(record.to_dict(), allow_nan=False)
        with self.trace_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{line}\n")
            handle.flush()

    def read_traces(self) -> list[models.TraceRecord]:
        """Reads all trace records from ``trace.jsonl``.

        Returns:
          Ordered list of :class:`models.TraceRecord` entries, or an empty
          list if no trace file exists yet.
        """
        if not self.trace_path.exists():
            return []
        records: list[models.TraceRecord] = []
        with self.trace_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                records.append(
                    models.TraceRecord.from_dict(json.loads(stripped))
                )
        return records

    def save_checkpoint(self, state: Mapping[str, Any]) -> None:
        """Atomically persists checkpoint state to ``checkpoint.json``.

        Args:
          state: Serializable checkpoint dictionary.
        """
        _atomic_write_json(self.checkpoint_path, state)

    def load_checkpoint(self) -> dict[str, Any] | None:
        """Loads the saved checkpoint dictionary if present.

        Returns:
          Parsed checkpoint dictionary, or None if no checkpoint exists.
        """
        if not self.checkpoint_path.exists():
            return None
        with self.checkpoint_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise exceptions.ConfigError(
                f"Checkpoint file must contain a JSON object: "
                f"{self.checkpoint_path}"
            )
        return data

    def save_best_program(self, code: str) -> None:
        """Atomically writes the current best program to ``best_program.py``.

        Args:
          code: Full Python source code of the best candidate.
        """
        _atomic_write_text(self.best_program_path, code)

    def save_llm_call_log(
        self,
        iteration: int,
        payload: Mapping[str, Any],
    ) -> pathlib.Path:
        """Atomically saves an LLM call audit log under ``llm_calls/``.

        Args:
          iteration: Zero-based or one-based iteration index.
          payload: JSON-serializable prompt, response, and metadata mapping.

        Returns:
          Path to the written JSON log file.
        """
        log_path = self.llm_calls_dir / f"iter_{iteration:05d}.json"
        _atomic_write_json(log_path, payload)
        return log_path

    def save_task_config(self, task_config: config.TaskConfig) -> None:
        """Atomically persists the task configuration snapshot.

        Args:
          task_config: Task configuration to save to ``task_config.json``.
        """
        _atomic_write_json(self.task_config_path, task_config.to_dict())

    def load_task_config(self) -> config.TaskConfig:
        """Loads the task configuration snapshot from ``task_config.json``.

        Returns:
          Reconstructed :class:`config.TaskConfig` instance.

        Raises:
          ConfigError: If ``task_config.json`` is missing or malformed.
        """
        if not self.task_config_path.exists():
            raise exceptions.ConfigError(
                f"Task config snapshot not found: {self.task_config_path}"
            )
        try:
            with self.task_config_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            raise exceptions.ConfigError(
                f"Failed to read {self.task_config_path}: {error}"
            ) from error
        if not isinstance(data, Mapping):
            raise exceptions.ConfigError(
                f"Task config snapshot must be a JSON object: "
                f"{self.task_config_path}"
            )
        return config.TaskConfig.from_dict(data)
