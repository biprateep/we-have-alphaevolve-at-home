# Copyright 2026 local-alphaevolve contributors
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

"""Unit and integration tests for ``local_alphaevolve.mcp_server``."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
import pathlib
import shutil
import textwrap
from typing import Any

import pytest

from local_alphaevolve import mcp_server

_SEED_CODE = textwrap.dedent(
    """\
    def compute_value() -> float:
        # EVOLVE-BLOCK-START
        return 1.0
        # EVOLVE-BLOCK-END
    """
)

_EVALUATOR_CODE = textwrap.dedent(
    """\
    import importlib.util


    def evaluate(program_path: str) -> dict[str, object]:
        spec = importlib.util.spec_from_file_location("cand", program_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        value = float(module.compute_value())
        if value > 10.0:
            return {
                "passed": False,
                "score": float("-inf"),
                "diagnostics": f"Value {value} exceeds cap 10.0.",
                "error": "cap exceeded",
            }
        return {
            "passed": True,
            "score": value,
            "metrics": {"value": value, "headroom": 10.0 - value},
            "features": {"bucket": value / 10.0},
            "diagnostics": f"Evaluated value={value:.2f}.",
        }
    """
)


def _make_diff_response(old_val: str, new_val: str, rationale: str) -> str:
    """Builds a valid JSON mutation response changing ``return <old>``."""
    diff = (
        "<<<<<<< SEARCH\n"
        f"    return {old_val}\n"
        "=======\n"
        f"    return {new_val}\n"
        ">>>>>>> REPLACE"
    )
    return json.dumps({"rationale": rationale, "diff": diff})


def _scaffold_demo_task(
    task_dir: pathlib.Path, max_iterations: int = 2
) -> None:
    """Scaffolds the shared scalar test task inside ``task_dir``."""
    result = mcp_server.scaffold_task(
        task_dir=str(task_dir),
        name="flow_task",
        problem_description="Maximize compute_value() without exceeding 10.0.",
        seed_code=_SEED_CODE,
        evaluator_code=_EVALUATOR_CODE,
        backend="mock",
        max_iterations=max_iterations,
    )
    assert result["ok"] is True


class _FakeServerApp:
    """Minimal stub implementing the MCP ``.tool()`` decorator contract."""

    def __init__(self) -> None:
        self.registered: dict[str, Callable[..., Any]] = {}

    def _register(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        self.registered[fn.__name__] = fn
        return fn

    def tool(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        return self._register


def test_ping_and_list_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies backend detection and ping payload structure."""
    fake_paths = {
        "agy": "/usr/local/bin/agy",
        "claude": None,
        "codex": "/usr/local/bin/codex",
    }

    def fake_which(binary: str) -> str | None:
        return fake_paths.get(binary)

    monkeypatch.setattr(shutil, "which", fake_which)

    backends = mcp_server.list_backends()
    assert backends["ok"] is True
    assert backends["available_cli_backends"] == ["agy", "codex"]
    assert backends["recommended_backend"] == "agy"
    assert backends["backends"]["agy"]["path"] == "/usr/local/bin/agy"
    assert backends["backends"]["claude"]["available"] is False
    assert backends["backends"]["mock"]["available"] is True

    pong = mcp_server.ping()
    assert pong["ok"] is True
    assert pong["server"] == "local-alphaevolve"
    assert pong["recommended_backend"] == "agy"
    assert isinstance(pong["mcp_installed"], bool)
    assert pong["nested_isolation"] is True
    assert pong["detected_outer_harness"] in (None, "agy", "claude", "codex")


def test_ping_outer_harness_and_minimal_effort(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Verifies outer harness env detection and ``minimal`` effort support."""
    for env_key in list(os.environ):
        if env_key == "CLAUDECODE" or env_key.startswith(
            ("CLAUDE_CODE_", "ANTIGRAVITY_", "AGY_", "CODEX_")
        ):
            monkeypatch.delenv(env_key, raising=False)
    assert mcp_server.ping()["detected_outer_harness"] is None

    monkeypatch.setenv("CLAUDECODE", "1")
    assert mcp_server.ping()["detected_outer_harness"] == "claude"

    monkeypatch.delenv("CLAUDECODE")
    monkeypatch.setenv("ANTIGRAVITY_AGENT", "1")
    assert mcp_server.ping()["detected_outer_harness"] == "agy"

    monkeypatch.delenv("ANTIGRAVITY_AGENT")
    monkeypatch.setenv("CODEX_THREAD_ID", "thread-1")
    assert mcp_server.ping()["detected_outer_harness"] == "codex"

    task_dir = tmp_path / "minimal_effort_task"
    scaffolded = mcp_server.scaffold_task(
        task_dir=str(task_dir),
        name="minimal_effort_task",
        problem_description="Test minimal effort acceptance.",
        seed_code=_SEED_CODE,
        evaluator_code=_EVALUATOR_CODE,
        backend="codex",
        effort="minimal",
    )
    assert scaffolded["ok"] is True


def test_scaffold_and_validate_task_success(tmp_path: pathlib.Path) -> None:
    """Scaffolds a task and confirms validate_task passes on the seed."""
    task_dir = tmp_path / "scalar_task"
    _scaffold_demo_task(task_dir, max_iterations=4)
    assert (task_dir / "seed_program.py").is_file()
    assert (task_dir / "evaluator.py").is_file()
    assert (task_dir / "config.yaml").is_file()

    duplicate = mcp_server.scaffold_task(
        task_dir=str(task_dir),
        name="scalar_task",
        problem_description="Duplicate",
        seed_code=_SEED_CODE,
        evaluator_code=_EVALUATOR_CODE,
        backend="mock",
    )
    assert duplicate["ok"] is False
    assert "overwrite" in duplicate["error"]

    validated = mcp_server.validate_task(str(task_dir))
    assert validated["ok"] is True
    assert validated["syntax_valid"] is True
    assert validated["mutable_block_count"] == 1
    assert validated["eval_result"]["passed"] is True
    assert validated["eval_result"]["score"] == pytest.approx(1.0)


def test_scaffold_and_validate_error_cases(tmp_path: pathlib.Path) -> None:
    """Reports syntax errors and missing evolve markers cleanly."""
    bad_syntax = mcp_server.scaffold_task(
        task_dir=str(tmp_path / "bad_syntax"),
        name="bad_syntax",
        problem_description="Broken seed",
        seed_code="def broken(:\n    pass\n",
        evaluator_code=_EVALUATOR_CODE,
        backend="mock",
    )
    assert bad_syntax["ok"] is False

    missing_markers = mcp_server.scaffold_task(
        task_dir=str(tmp_path / "no_markers"),
        name="no_markers",
        problem_description="Missing markers",
        seed_code="def compute_value() -> float:\n    return 1.0\n",
        evaluator_code=_EVALUATOR_CODE,
        backend="mock",
    )
    assert missing_markers["ok"] is False

    missing_dir = mcp_server.validate_task(str(tmp_path / "does_not_exist"))
    assert missing_dir["ok"] is False
    assert missing_dir["stage"] == "config"


def test_run_inspect_and_get_best(tmp_path: pathlib.Path) -> None:
    """Exercises run_evolution, inspect_run, and get_best_program."""
    task_dir = tmp_path / "flow_task"
    run_dir = tmp_path / "flow_run"
    _scaffold_demo_task(task_dir)

    responses = [
        _make_diff_response("1.0", "5.0", "Increase baseline to 5.0"),
        _make_diff_response("5.0", "25.0", "Overshoot cap to test error log"),
    ]
    run_out = mcp_server.run_evolution(
        task_dir=str(task_dir),
        output_dir=str(run_dir),
        iterations=2,
        backend="mock",
        seed=7,
        mock_responses=responses,
    )
    assert run_out["ok"] is True
    assert run_out["summary"]["completed_iterations"] == 2
    assert run_out["summary"]["best_score"] == pytest.approx(5.0)

    inspected = mcp_server.inspect_run(str(run_dir), top_k=5)
    assert inspected["ok"] is True
    assert inspected["completed_iterations"] == 2
    assert inspected["best_score"] == pytest.approx(5.0)
    assert inspected["pareto_front_size"] >= 1
    assert len(inspected["top_candidates"]) >= 2
    assert inspected["recent_errors"]
    assert inspected["best_program_path"] == str(run_dir / "best_program.py")

    best = mcp_server.get_best_program(str(run_dir))
    assert best["ok"] is True
    assert best["score"] == pytest.approx(5.0)
    assert "return 5.0" in best["code"]
    assert "5.00" in best["diagnostics"]


def test_resume_evolution_continues_from_checkpoint(
    tmp_path: pathlib.Path,
) -> None:
    """Resumes a completed mock run and verifies score improvement."""
    task_dir = tmp_path / "resume_task"
    run_dir = tmp_path / "resume_run"
    _scaffold_demo_task(task_dir, max_iterations=1)

    responses = [
        _make_diff_response("1.0", "5.0", "First improvement to 5.0"),
        _make_diff_response("5.0", "9.0", "Second improvement to 9.0"),
    ]
    initial = mcp_server.run_evolution(
        task_dir=str(task_dir),
        output_dir=str(run_dir),
        iterations=1,
        backend="mock",
        seed=7,
        mock_responses=responses,
    )
    assert initial["ok"] is True
    assert initial["summary"]["best_score"] == pytest.approx(5.0)

    resumed = mcp_server.resume_evolution(
        run_dir=str(run_dir),
        extra_iterations=1,
    )
    assert resumed["ok"] is True
    assert resumed["summary"]["completed_iterations"] == 2
    assert resumed["summary"]["best_score"] == pytest.approx(9.0)

    best_after = mcp_server.get_best_program(str(run_dir))
    assert best_after["ok"] is True
    assert "return 9.0" in best_after["code"]


def test_cli_call_mode_and_error_handling(
    capsys: pytest.CaptureFixture[str],
    tmp_path: pathlib.Path,
) -> None:
    """Verifies CLI JSON mode output and exit codes."""
    assert mcp_server.main(["list"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["ok"] is True
    assert "ping" in listed["tools"]
    assert "run_evolution" in listed["tools"]

    assert mcp_server.main(["call", "ping", "{}"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    missing_args = json.dumps({"run_dir": str(tmp_path / "missing_run")})
    assert mcp_server.main(["call", "inspect_run", missing_args]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    assert mcp_server.main(["call", "nonexistent_tool", "{}"]) == 1
    assert mcp_server.main(["call", "ping", "{not-json"]) == 1


def test_register_tools_binds_all_handlers() -> None:
    """Verifies register_tools registers every handler in TOOLS."""
    fake_app = _FakeServerApp()
    returned = mcp_server.register_tools(fake_app)
    assert returned is fake_app
    assert set(fake_app.registered) == set(mcp_server.TOOLS)
