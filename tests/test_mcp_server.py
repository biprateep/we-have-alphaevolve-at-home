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

from local_alphaevolve import config
from local_alphaevolve import mcp_server
from local_alphaevolve.llm import discovery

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
    assert pong["server"] == "algo-evolve"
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


def test_flexible_budgets_in_run_resume_and_inspect(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies target_score and max_stagnant_iterations via MCP tools."""
    task_dir = tmp_path / "budget_task"
    run_dir = tmp_path / "budget_run"
    _scaffold_demo_task(task_dir, max_iterations=10)

    responses = [
        _make_diff_response("1.0", "5.0", "Hit target score 5.0 immediately"),
        _make_diff_response("5.0", "25.0", "Non-improving overshoot"),
        _make_diff_response("5.0", "25.0", "Second non-improving overshoot"),
    ]
    run_out = mcp_server.run_evolution(
        task_dir=str(task_dir),
        output_dir=str(run_dir),
        backend="mock",
        seed=7,
        mock_responses=responses,
        unlimited=True,
        target_score=5.0,
        max_wall_time_seconds=60.0,
    )
    assert run_out["ok"] is True
    assert run_out["summary"]["completed_iterations"] == 1
    assert run_out["summary"]["stop_reason"] == "target_score"

    inspected = mcp_server.inspect_run(str(run_dir))
    assert inspected["ok"] is True
    assert inspected["stop_reason"] == "target_score"
    assert inspected["stagnant_iterations"] == 0
    assert inspected["elapsed_wall_time_seconds"] >= 0.0

    resumed = mcp_server.resume_evolution(
        run_dir=str(run_dir),
        extra_iterations=5,
        target_score=9.5,
        max_stagnant_iterations=1,
    )
    assert resumed["ok"] is True
    assert resumed["summary"]["completed_iterations"] == 2
    assert resumed["summary"]["stop_reason"] == "max_stagnant_iterations"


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


def _synthetic_agy_models() -> list[discovery.ModelInfo]:
    """Returns synthetic agy models including an effort-variant family."""
    return [
        discovery.ModelInfo(
            backend="agy",
            model_id="synth-agy-fast",
            display_name="Synth Agy Fast",
            supported_efforts=("low", "medium"),
            default_effort="low",
            source="synthetic",
            recommended_tier="fast",
        ),
        discovery.ModelInfo(
            backend="agy",
            model_id="synth-agy-pro",
            display_name="Synth Agy Pro",
            supported_efforts=("low", "medium", "high"),
            default_effort="medium",
            source="synthetic",
            recommended_tier="frontier",
            effort_variants={
                "low": "synth-agy-pro-low",
                "medium": "synth-agy-pro-medium",
                "high": "synth-agy-pro-high",
            },
            is_user_default=True,
        ),
    ]


def _synthetic_catalog() -> dict[str, list[discovery.ModelInfo]]:
    """Returns deterministic synthetic models for isolated MCP tests."""
    return {
        "agy": _synthetic_agy_models(),
        "claude": [
            discovery.ModelInfo(
                backend="claude",
                model_id="sonnet",
                display_name="Synthetic Sonnet",
                supported_efforts=("low", "medium", "high", "xhigh", "max"),
                default_effort="high",
                source="synthetic",
                recommended_tier="medium",
            ),
        ],
        "codex": [
            discovery.ModelInfo(
                backend="codex",
                model_id="synth-codex-main",
                display_name="Synth Codex Main",
                supported_efforts=("minimal", "low", "medium", "high", "ultra"),
                default_effort="medium",
                source="synthetic",
                recommended_tier="frontier",
            ),
        ],
        "openai": [],
    }


def _patch_synthetic_discovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Isolates profile path and monkeypatches live model discovery."""
    monkeypatch.setenv(
        "ALGO_EVOLVE_PROFILES_PATH", str(tmp_path / "profiles.yaml")
    )
    catalog = _synthetic_catalog()

    def _fake_discover(
        backend: str | None = None,
        api_base: str | None = None,
        timeout_seconds: float = 15.0,
    ) -> dict[str, list[discovery.ModelInfo]]:
        del api_base, timeout_seconds  # Unused in synthetic test stub.
        if backend is None:
            return dict(catalog)
        if backend not in catalog:
            raise ValueError(f"Unsupported backend for discovery: {backend!r}")
        return {backend: list(catalog[backend])}

    monkeypatch.setattr(discovery, "discover_models", _fake_discover)


def test_get_launch_questionnaire_dynamic_rounds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Verifies 3-round questionnaire adapts to CLIs, models, and runtime."""
    task_dir = tmp_path / "quest_task"
    _scaffold_demo_task(task_dir)
    _patch_synthetic_discovery(monkeypatch, tmp_path)

    fake_paths = {
        "agy": "/usr/local/bin/agy",
        "claude": "/usr/local/bin/claude",
        "codex": "/usr/local/bin/codex",
    }
    monkeypatch.setattr(shutil, "which", fake_paths.get)

    full = mcp_server.get_launch_questionnaire(
        str(task_dir), seed_runtime_seconds=8.0
    )
    assert full["ok"] is True
    assert len(full["rounds"]) == 3
    assert [r["id"] for r in full["rounds"]] == [
        "backend_routing",
        "model_effort",
        "budget_search",
    ]
    assert "antigravity" in full["harness_rendering_hints"]
    r1_q1 = full["rounds"][0]["questions"][0]["options"]
    assert r1_q1[0]["id"] == "cross_cli_ensemble"
    assert r1_q1[0]["recommended"] is True

    r3_budget = full["rounds"][2]["questions"][0]["options"][0]
    assert r3_budget["config_patch"]["evolution"]["max_iterations"] == 15
    r3_search = full["rounds"][2]["questions"][1]["options"]
    assert r3_search[0]["id"] == "hybrid_islands_puct"
    assert r3_search[1]["id"] == "era_tree_search"


def test_get_launch_questionnaire_round_filter_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Verifies round_number filtering (1..3) and local_openai fallback."""
    task_dir = tmp_path / "quest_filter_task"
    _scaffold_demo_task(task_dir)
    _patch_synthetic_discovery(monkeypatch, tmp_path)

    only_r3 = mcp_server.get_launch_questionnaire(str(task_dir), round_number=3)
    assert only_r3["ok"] is True
    assert len(only_r3["rounds"]) == 1
    assert only_r3["rounds"][0]["id"] == "budget_search"

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    no_cli = mcp_server.get_launch_questionnaire(str(task_dir), round_number=1)
    assert no_cli["rounds"][0]["questions"][0]["options"][0]["id"] == (
        "local_openai"
    )
    assert (
        mcp_server.get_launch_questionnaire(str(task_dir), round_number=4)["ok"]
        is False
    )


def test_configure_task_selections_ensemble_and_atomic_write(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Applies ID/label selections, creates ensemble, and writes config.yaml."""
    task_dir = tmp_path / "cfg_task"
    _scaffold_demo_task(task_dir)
    _patch_synthetic_discovery(monkeypatch, tmp_path)
    monkeypatch.setattr(
        shutil, "which", {"agy": "/bin/agy", "claude": "/bin/claude"}.get
    )
    questionnaire = mcp_server.get_launch_questionnaire(
        str(task_dir), round_number=1
    )
    ensemble_label = questionnaire["rounds"][0]["questions"][0]["options"][0][
        "label"
    ]
    configured = mcp_server.configure_task(
        str(task_dir),
        selections={
            "backend_mode": ensemble_label,
            "routing_and_effort": "tiered_escalation",
            "schema_and_isolation": "pure_api_json_schema",
            "stopping_budget": "overnight_wall_time",
            "search_and_concurrency": "parallel_islands",
            "early_stop_guardrails": "plateau_guard",
        },
        overrides={"evolution.target_score": 9.5},
    )
    assert configured["ok"] is True and configured["dry_run"] is False
    summary = configured["effective_summary"]
    assert summary["ensemble_size"] == 3
    assert summary["ensemble_strategy"] == "tiered"
    assert summary["max_iterations"] is None
    assert summary["max_wall_time_seconds"] == pytest.approx(7200.0)
    assert summary["target_score"] == pytest.approx(9.5)
    assert summary["max_workers"] == 2
    reloaded = config.load_task_config(task_dir)
    assert len(reloaded.llm_ensemble) == 3
    assert all(member.use_json_schema for member in reloaded.llm_ensemble)
    raw_yaml = (task_dir / "config.yaml").read_text(encoding="utf-8")
    assert "seed_program_path: seed_program.py" in raw_yaml
    assert "evaluator_path: evaluator.py" in raw_yaml


def test_configure_task_dry_run_overrides_and_errors(
    tmp_path: pathlib.Path,
) -> None:
    """Tests dry_run, dotted/nested overrides, and invalid selection errors."""
    task_dir = tmp_path / "dry_task"
    _scaffold_demo_task(task_dir)
    before_yaml = (task_dir / "config.yaml").read_text(encoding="utf-8")

    dry = mcp_server.configure_task(
        str(task_dir),
        selections={"stopping_budget": "quick_smoke"},
        overrides={
            "llm.model": "custom-model",
            "archive": {"num_islands": 4},
        },
        dry_run=True,
    )
    assert dry["ok"] is True
    assert dry["dry_run"] is True
    assert dry["effective_summary"]["model"] == "custom-model"
    assert dry["effective_summary"]["num_islands"] == 4
    assert (task_dir / "config.yaml").read_text(encoding="utf-8") == before_yaml

    bad_sel = mcp_server.configure_task(
        str(task_dir), selections={"stopping_budget": "does_not_exist"}
    )
    assert bad_sel["ok"] is False
    bad_override = mcp_server.configure_task(
        str(task_dir), overrides={"evolution.nonexistent_field": 1}
    )
    assert bad_override["ok"] is False


def test_era_options_in_scaffold_and_configure(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies ERA options in scaffold_task and configure_task."""
    task_dir = tmp_path / "era_task"
    scaffolded = mcp_server.scaffold_task(
        task_dir=str(task_dir),
        name="era_task",
        problem_description="Maximize compute_value() safely.",
        seed_code=_SEED_CODE,
        evaluator_code=_EVALUATOR_CODE,
        backend="mock",
        research_ideas=["Try direct jump to 6.0", "Try refined jump to 8.0"],
        selection_strategy="hybrid",
        prompt_style="hybrid",
    )
    assert scaffolded["ok"] is True
    loaded = config.load_task_config(task_dir)
    assert loaded.archive.selection_strategy == "hybrid"
    assert loaded.evolution.prompt_style == "hybrid"
    assert len(loaded.research_ideas) == 2

    configured = mcp_server.configure_task(
        str(task_dir),
        selections={"search_and_concurrency": "era_tree_search"},
        research_ideas=["Use ERA PUCT tree search"],
    )
    assert configured["ok"] is True
    summary = configured["effective_summary"]
    assert summary["selection_strategy"] == "puct"
    assert summary["puct_c"] == pytest.approx(1.0)
    assert summary["prompt_style"] == "era_plan_rewrite"
    assert summary["research_ideas"] == ["Use ERA PUCT tree search"]
    assert configured["cli_command"].startswith("algo-evolve run --task ")


def test_era_invalid_scaffold_strategy_rejected(tmp_path: pathlib.Path) -> None:
    """Rejects unsupported ERA selection_strategy values during scaffold."""
    bad = mcp_server.scaffold_task(
        task_dir=str(tmp_path / "bad_era"),
        name="bad_era",
        problem_description="Invalid ERA options.",
        seed_code=_SEED_CODE,
        evaluator_code=_EVALUATOR_CODE,
        backend="mock",
        selection_strategy="unknown_strategy",
    )
    assert bad["ok"] is False


def test_era_options_in_run_evolution(tmp_path: pathlib.Path) -> None:
    """Verifies ERA overrides passed directly to run_evolution."""
    task_dir = tmp_path / "era_run_task"
    _scaffold_demo_task(task_dir, max_iterations=1)
    run_dir = tmp_path / "era_run"
    era_run = mcp_server.run_evolution(
        task_dir=str(task_dir),
        output_dir=str(run_dir),
        iterations=1,
        backend="mock",
        seed=7,
        mock_responses=[
            _make_diff_response("1.0", "6.0", "Jump to 6.0 under ERA")
        ],
        selection_strategy="hybrid",
        prompt_style="hybrid",
        research_ideas=["Test hybrid override at run time"],
    )
    assert era_run["ok"] is True
    assert era_run["summary"]["best_score"] == pytest.approx(6.0)
    saved_cfg = json.loads(
        (run_dir / "task_config.json").read_text(encoding="utf-8")
    )
    assert saved_cfg["archive"]["selection_strategy"] == "hybrid"
    assert saved_cfg["evolution"]["prompt_style"] == "hybrid"
    assert saved_cfg["research_ideas"] == ["Test hybrid override at run time"]


def test_list_models_tool_with_synthetic_discovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Verifies list_models wraps discover_models cleanly."""
    _patch_synthetic_discovery(monkeypatch, tmp_path)

    all_models = mcp_server.list_models()
    assert all_models["ok"] is True
    assert set(all_models["models"]) == {"agy", "claude", "codex", "openai"}
    assert all_models["models"]["codex"][0]["model_id"] == "synth-codex-main"

    only_agy = mcp_server.list_models(backend="agy")
    assert only_agy["ok"] is True
    assert list(only_agy["models"]) == ["agy"]
    assert only_agy["models"]["agy"][1]["effort_variants"]["high"] == (
        "synth-agy-pro-high"
    )

    bad = mcp_server.list_models(backend="unknown_backend")
    assert bad["ok"] is False


def test_manage_profiles_crud_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Tests list, save, show, delete, and validation in manage_profiles."""
    _patch_synthetic_discovery(monkeypatch, tmp_path)

    empty = mcp_server.manage_profiles("list")
    assert empty["ok"] is True and empty["count"] == 0

    saved = mcp_server.manage_profiles(
        "save",
        name="fast-codex",
        profile_data={
            "backend": "codex",
            "model": "synth-codex-main",
            "effort": "low",
        },
    )
    assert saved["ok"] is True and saved["name"] == "fast-codex"

    shown = mcp_server.manage_profiles("show", name="fast-codex")
    assert shown["ok"] is True
    assert shown["profile"]["model"] == "synth-codex-main"

    deleted = mcp_server.manage_profiles("delete", name="fast-codex")
    assert deleted["ok"] is True and deleted["deleted"] is True
    assert mcp_server.manage_profiles("show", name="fast-codex")["ok"] is False
    assert mcp_server.manage_profiles("invalid")["ok"] is False


def test_round2_single_backend_models_and_filtered_efforts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Verifies Round 2 single-backend live model and effort picker."""
    task_dir = tmp_path / "r2_single_task"
    _scaffold_demo_task(task_dir)
    _patch_synthetic_discovery(monkeypatch, tmp_path)

    resp = mcp_server.get_launch_questionnaire(
        str(task_dir),
        round_number=2,
        selected_backends=["codex"],
    )
    assert resp["ok"] is True
    r2 = resp["rounds"][0]
    assert r2["id"] == "model_effort" and r2["mode"] == "single_backend"
    model_opts = r2["questions"][0]["options"]
    assert model_opts[0]["id"] == "vendor_default"
    assert model_opts[0]["recommended"] is True
    assert model_opts[1]["id"] == "model:synth-codex-main"
    assert "source=synthetic" in model_opts[1]["description"]
    effort_ids = [opt["id"] for opt in r2["questions"][1]["options"]]
    assert effort_ids[0] == "effort_default"
    assert "effort_ultra" in effort_ids
    assert "effort_xhigh" not in effort_ids


def test_round2_multi_backend_ensemble_and_saved_profiles_in_round1(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Verifies Round 1 saved profiles and Round 2 live ensemble mapping."""
    task_dir = tmp_path / "r2_multi_task"
    _scaffold_demo_task(task_dir)
    _patch_synthetic_discovery(monkeypatch, tmp_path)
    mcp_server.manage_profiles(
        "save",
        name="saved-team",
        profile_data={"backend": "claude", "model": "sonnet"},
    )

    r1 = mcp_server.get_launch_questionnaire(str(task_dir), round_number=1)
    assert r1["rounds"][0]["questions"][0]["id"] == "saved_profile"
    prof_ids = [opt["id"] for opt in r1["rounds"][0]["questions"][0]["options"]]
    assert "profile:saved-team" in prof_ids

    r2 = mcp_server.get_launch_questionnaire(
        str(task_dir),
        round_number=2,
        selected_backends=["agy", "claude", "codex"],
    )
    ens_q = r2["rounds"][0]["questions"][0]
    assert ens_q["id"] == "ensemble_model_mapping"
    live_opt = ens_q["options"][0]
    assert live_opt["id"] == "live_discovered_ensemble"
    assert live_opt["recommended"] is True
    arms = live_opt["config_patch"]["llm_ensemble"]
    assert [arm["tier"] for arm in arms] == ["fast", "medium", "frontier"]


def test_configure_task_effort_timeouts_and_agy_variant_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Auto-scales timeouts by effort and resolves agy effort-variant IDs."""
    task_dir = tmp_path / "timeout_task"
    _scaffold_demo_task(task_dir)
    _patch_synthetic_discovery(monkeypatch, tmp_path)

    agy_cfg = mcp_server.configure_task(
        str(task_dir),
        selected_backends=["agy"],
        selections={
            "model_selection": "model:synth-agy-pro",
            "effort_level": "effort_high",
        },
    )
    assert agy_cfg["ok"] is True
    summary = agy_cfg["effective_summary"]
    assert summary["model"] == "synth-agy-pro-high"
    assert summary["effort"] is None
    assert summary["timeout_seconds"] == 240

    custom = mcp_server.configure_task(
        str(task_dir),
        selected_backends=["claude"],
        selections={
            "model_selection": "model:sonnet",
            "effort_level": "effort_xhigh",
        },
        overrides={"llm.timeout_seconds": 99},
    )
    assert custom["ok"] is True
    assert custom["effective_summary"]["effort"] == "xhigh"
    assert custom["effective_summary"]["timeout_seconds"] == 99


def test_configure_task_save_and_apply_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Persists a profile via save_as_profile and reapplies it cleanly."""
    task_a = tmp_path / "prof_task_a"
    task_b = tmp_path / "prof_task_b"
    _scaffold_demo_task(task_a)
    _scaffold_demo_task(task_b)
    _patch_synthetic_discovery(monkeypatch, tmp_path)

    saved = mcp_server.configure_task(
        str(task_a),
        selected_backends=["codex"],
        selections={
            "model_selection": "model:synth-codex-main",
            "effort_level": "effort_ultra",
        },
        save_as_profile="codex-ultra",
    )
    assert saved["ok"] is True
    assert saved["saved_profile"] == "codex-ultra"
    assert saved["effective_summary"]["timeout_seconds"] == 300

    applied = mcp_server.configure_task(
        str(task_b),
        profile="codex-ultra",
    )
    assert applied["ok"] is True
    assert applied["profile_applied"] == "codex-ultra"
    assert applied["effective_summary"]["backend"] == "codex"
    assert applied["effective_summary"]["model"] == "synth-codex-main"
    assert applied["effective_summary"]["effort"] == "ultra"
    assert applied["effective_summary"]["timeout_seconds"] == 300


def test_inspect_run_includes_engine_performance(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies inspect_run reports per-arm latency and reward telemetry."""
    task_dir = tmp_path / "perf_task"
    run_dir = tmp_path / "perf_run"
    _scaffold_demo_task(task_dir, max_iterations=1)
    run_out = mcp_server.run_evolution(
        task_dir=str(task_dir),
        output_dir=str(run_dir),
        iterations=1,
        backend="mock",
        seed=7,
        mock_responses=[_make_diff_response("1.0", "7.0", "Jump to 7.0")],
    )
    assert run_out["ok"] is True

    inspected = mcp_server.inspect_run(str(run_dir))
    assert inspected["ok"] is True
    perf = inspected["engine_performance"]
    assert perf and isinstance(perf, dict)
    arm_stats = next(iter(perf.values()))
    assert arm_stats["calls"] >= 1
    assert arm_stats["accepted"] >= 1
    assert "avg_latency_seconds" in arm_stats
    assert "mean_reward" in arm_stats
    assert "reward_per_minute" in arm_stats
    assert arm_stats["best_score"] == pytest.approx(7.0)


def test_register_tools_binds_all_handlers() -> None:
    """Verifies register_tools registers all 12 handlers in TOOLS."""
    fake_app = _FakeServerApp()
    returned = mcp_server.register_tools(fake_app)
    assert returned is fake_app
    assert len(mcp_server.TOOLS) == 12
    assert "list_models" in mcp_server.TOOLS
    assert "manage_profiles" in mcp_server.TOOLS
    assert set(fake_app.registered) == set(mcp_server.TOOLS)
