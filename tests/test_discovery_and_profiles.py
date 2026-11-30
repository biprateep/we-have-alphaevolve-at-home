# Copyright 2026 local-alphaevolve contributors.
# SPDX-License-Identifier: Apache-2.0
"""Tests for model discovery, effort resolution, profiles, and telemetry."""

import json
import math
import pathlib
import urllib.error
import urllib.request

import pytest

from local_alphaevolve import cli
from local_alphaevolve import config
from local_alphaevolve import controller
from local_alphaevolve import exceptions
from local_alphaevolve import models
from local_alphaevolve import profiles
from local_alphaevolve.llm import cli_engines
from local_alphaevolve.llm import discovery

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class _FakeModelsResponse:
    """Minimal context-manager HTTP response stub for /models tests."""

    def __init__(self, body: str) -> None:
        self._payload = body.encode("utf-8")

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> "_FakeModelsResponse":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None


def test_parse_agy_models_output_and_effort_variant_omits_flag():
    raw_stdout = (
        "\r\x1b[36mFetching available models...\x1b[0m\r"
        "synth-alpha-low     Synth Alpha (Low)\n"
        "synth-alpha-medium  Synth Alpha (Medium)\n"
        "synth-alpha-xhigh   Synth Alpha (XHigh)\n"
        "synth-orch          Synth Orchestrator\n"
    )
    parsed = discovery.parse_agy_models_output(raw_stdout)
    assert [item.model_id for item in parsed] == ["synth-alpha", "synth-orch"]

    alpha = parsed[0]
    assert alpha.display_name == "Synth Alpha"
    assert alpha.supported_efforts == ("low", "medium", "xhigh")
    assert alpha.default_effort == "medium"
    assert alpha.effort_variants == {
        "low": "synth-alpha-low",
        "medium": "synth-alpha-medium",
        "xhigh": "synth-alpha-xhigh",
    }
    assert not parsed[1].effort_variants

    cfg = config.LLMBackendConfig(
        backend="agy",
        model="synth-alpha-xhigh",
        effort="high",
    )
    cmd = cli_engines.AgyCLIEngine(cfg).build_command("Mutate")
    assert "--model" in cmd
    assert cmd[cmd.index("--model") + 1] == "synth-alpha-xhigh"
    assert "--effort" not in cmd


def test_discover_codex_models_cache_filtering_sorting_and_fallback(tmp_path):
    codex_dir = tmp_path / "codex_home"
    codex_dir.mkdir()
    (codex_dir / "config.toml").write_text(
        'model = "synth-codex-pro"\nmodel_reasoning_effort = "ultra"\n',
        encoding="utf-8",
    )
    cache_payload = {
        "models": [
            {
                "slug": "synth-hidden",
                "display_name": "Hidden Internal",
                "visibility": "hide",
                "priority": 1,
                "default_reasoning_level": "high",
                "supported_reasoning_levels": [{"effort": "high"}],
            },
            {
                "slug": "synth-codex-mini",
                "display_name": "Synth Codex Mini",
                "visibility": "list",
                "priority": 20,
                "default_reasoning_level": "low",
                "supported_reasoning_levels": [
                    {"effort": "low"},
                    {"effort": "medium"},
                ],
            },
            {
                "slug": "synth-codex-pro",
                "display_name": "Synth Codex Pro",
                "visibility": "list",
                "priority": 5,
                "default_reasoning_level": "medium",
                "supported_reasoning_levels": [
                    {"effort": "medium"},
                    {"effort": "max"},
                    {"effort": "ultra"},
                ],
            },
        ]
    }
    (codex_dir / "models_cache.json").write_text(
        json.dumps(cache_payload), encoding="utf-8"
    )

    items = discovery.discover_codex_models(codex_home=codex_dir)
    assert [item.model_id for item in items] == [
        "synth-codex-pro",
        "synth-codex-mini",
    ]
    assert items[0].is_user_default is True
    assert items[0].default_effort == "medium"
    assert items[0].supported_efforts == ("medium", "max", "ultra")
    assert items[0].source == "codex_cache"

    empty_dir = tmp_path / "empty_codex"
    empty_dir.mkdir()
    fallback = discovery.discover_codex_models(codex_home=empty_dir)
    assert fallback
    assert all(item.source == "fallback" for item in fallback)
    assert "gpt-5.4" in [item.model_id for item in fallback]

    for level in ("max", "ultra"):
        cmd = cli_engines.CodexCLIEngine(
            config.LLMBackendConfig(backend="codex", effort=level)
        ).build_command("Mutate")
        assert f'model_reasoning_effort="{level}"' in cmd


def test_discover_claude_models_settings_aliases_and_native_xhigh(tmp_path):
    claude_dir = tmp_path / "claude_cfg"
    claude_dir.mkdir()
    (claude_dir / "settings.json").write_text(
        json.dumps({"model": "synth-custom-alias", "effortLevel": "xhigh"}),
        encoding="utf-8",
    )
    items = discovery.discover_claude_models(claude_config_dir=claude_dir)
    assert items[0].model_id == "synth-custom-alias"
    assert items[0].source == "claude_settings"
    assert items[0].default_effort == "xhigh"
    assert items[0].is_user_default is True

    by_id = {item.model_id: item for item in items}
    assert by_id["opus"].default_effort == "medium"
    assert by_id["sonnet"].default_effort == "high"
    assert by_id["haiku"].default_effort == "medium"
    assert by_id["default"].default_effort is None

    cmd = cli_engines.ClaudeCLIEngine(
        config.LLMBackendConfig(backend="claude", effort="xhigh")
    ).build_command("Mutate")
    assert cmd[cmd.index("--effort") + 1] == "xhigh"


def _fake_models_urlopen(request, timeout=None):
    del timeout
    assert request.full_url == "http://127.0.0.1:8000/v1/models"
    return _FakeModelsResponse(
        json.dumps(
            {
                "data": [
                    {"id": "local-coder-32b"},
                    {"id": "local-mini-8b"},
                ]
            }
        )
    )


def _offline_models_urlopen(request, timeout=None):
    del request, timeout
    raise urllib.error.URLError("connection refused")


def test_discover_openai_models_http_and_offline_fallback(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _fake_models_urlopen)
    found = discovery.discover_openai_models(
        api_base="http://127.0.0.1:8000/v1"
    )
    assert [item.model_id for item in found] == [
        "local-coder-32b",
        "local-mini-8b",
    ]
    assert found[0].source == "openai_api"

    monkeypatch.setattr(urllib.request, "urlopen", _offline_models_urlopen)
    assert not discovery.discover_openai_models(
        api_base="http://127.0.0.1:8000/v1"
    )
    assert not discovery.discover_openai_models(api_base=None)


def test_effort_resolution_and_recommended_timeouts():
    assert discovery.resolve_effort_for_backend("agy", None) is None
    assert discovery.resolve_effort_for_backend("claude", "default") is None
    assert discovery.resolve_effort_for_backend("claude", "xhigh") == "xhigh"
    assert discovery.resolve_effort_for_backend("claude", "ultra") == "max"
    assert discovery.resolve_effort_for_backend("agy", "minimal") == "low"
    assert discovery.resolve_effort_for_backend("codex", "ultra") == "ultra"
    assert discovery.resolve_effort_for_backend("codex", "none") == "none"

    assert discovery.recommended_timeout_for_effort(None) == 180
    assert discovery.recommended_timeout_for_effort("low") == 120
    assert discovery.recommended_timeout_for_effort("medium") == 180
    assert discovery.recommended_timeout_for_effort("high") == 240
    assert discovery.recommended_timeout_for_effort("xhigh") == 300
    assert discovery.recommended_timeout_for_effort("ultra") == 300


def test_profiles_crud_and_apply_single_and_ensemble(tmp_path):
    store_path = tmp_path / "profiles.yaml"
    assert not profiles.list_profiles(store_path)

    profiles.save_profile(
        "fast-single",
        {
            "backend": "claude",
            "model": "sonnet",
            "effort": "low",
            "timeout_seconds": 120,
        },
        profiles_path=store_path,
    )
    profiles.save_profile(
        "tiered-mix",
        {
            "ensemble_strategy": "tiered",
            "llm_ensemble": [
                {
                    "backend": "mock",
                    "name": "fast_arm",
                    "tier": "fast",
                    "weight": 2.0,
                },
                {
                    "backend": "mock",
                    "name": "front_arm",
                    "tier": "frontier",
                    "weight": 1.0,
                },
            ],
        },
        profiles_path=store_path,
    )

    loaded_all = profiles.list_profiles(store_path)
    assert set(loaded_all) == {"fast-single", "tiered-mix"}
    assert profiles.load_profile("fast-single", store_path)["model"] == "sonnet"

    base_cfg = config.TaskConfig(name="demo", problem_description="Optimize.")
    single_cfg = profiles.apply_profile_to_config(
        base_cfg, "fast-single", store_path
    )
    assert single_cfg.llm.backend == "claude"
    assert single_cfg.llm.model == "sonnet"
    assert single_cfg.llm.effort == "low"
    assert not single_cfg.llm_ensemble

    ens_cfg = profiles.apply_profile_to_config(
        base_cfg, "tiered-mix", store_path
    )
    assert ens_cfg.evolution.ensemble_strategy == "tiered"
    assert [arm.name for arm in ens_cfg.llm_ensemble] == [
        "fast_arm",
        "front_arm",
    ]

    assert profiles.delete_profile("fast-single", store_path) is True
    assert profiles.delete_profile("fast-single", store_path) is False
    with pytest.raises(exceptions.ConfigError):
        profiles.load_profile("fast-single", store_path)


def test_summarize_engine_performance_latency_and_reward_per_minute():
    traces = [
        models.TraceRecord(
            iteration=0,
            status="seed",
            parent_id=None,
            candidate_id="seed",
            island_id=0,
            engine_name="seed",
            prompt="",
            raw_response="",
            rationale="",
            diff_applied="",
            eval_result=models.EvalResult(passed=True, score=1.0),
            error=None,
            timestamp="2026-01-01T00:00:00Z",
            latency_seconds=0.0,
        ),
        models.TraceRecord(
            iteration=1,
            status="accepted",
            parent_id="seed",
            candidate_id="cand_00001",
            island_id=0,
            engine_name="fast_arm",
            prompt="",
            raw_response="",
            rationale="",
            diff_applied="",
            eval_result=models.EvalResult(passed=True, score=2.0),
            error=None,
            timestamp="2026-01-01T00:00:02Z",
            latency_seconds=2.0,
        ),
        models.TraceRecord(
            iteration=2,
            status="patch_error",
            parent_id="cand_00001",
            candidate_id=None,
            island_id=0,
            engine_name="fast_arm",
            prompt="",
            raw_response="",
            rationale="",
            diff_applied="",
            eval_result=None,
            error="no match",
            timestamp="2026-01-01T00:00:05Z",
            latency_seconds=4.0,
        ),
    ]
    perf = controller.summarize_engine_performance(traces)
    assert "seed" not in perf
    fast = perf["fast_arm"]
    assert fast["calls"] == 2
    assert fast["accepted"] == 1
    assert fast["errors"] == 1
    assert fast["best_score"] == 2.0
    assert math.isclose(float(fast["avg_latency_seconds"] or 0.0), 3.0)
    assert math.isclose(float(fast["mean_reward"] or 0.0), 0.5)
    assert math.isclose(float(fast["reward_per_minute"] or 0.0), 10.0)


def test_cli_models_profiles_and_inspect_performance(
    monkeypatch,
    tmp_path,
    capsys,
):
    profiles_file = tmp_path / "profiles.yaml"
    monkeypatch.setenv("ALGO_EVOLVE_PROFILES_PATH", str(profiles_file))
    profiles.save_profile(
        "ci-mock",
        {"backend": "mock", "effort": "default"},
        profiles_path=profiles_file,
    )

    monkeypatch.setattr(
        discovery,
        "discover_models",
        lambda backend=None, api_base=None: {
            "claude": [
                discovery.ModelInfo(
                    backend="claude",
                    model_id="sonnet",
                    display_name="Claude Sonnet (alias)",
                    supported_efforts=("low", "medium", "high", "xhigh", "max"),
                    default_effort="high",
                    source="claude_aliases",
                )
            ]
        },
    )
    assert cli.main(["models", "--backend", "claude", "--json"]) == 0
    models_out = json.loads(capsys.readouterr().out)
    assert models_out["claude"][0]["model_id"] == "sonnet"

    assert cli.main(["profiles", "list", "--json"]) == 0
    assert "ci-mock" in json.loads(capsys.readouterr().out)
    assert cli.main(["profiles", "show", "ci-mock", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["backend"] == "mock"

    run_dir = tmp_path / "profile_run"
    task_dir = _REPO_ROOT / "examples" / "bin_packing"
    assert (
        cli.main(
            [
                "run",
                "--task",
                str(task_dir),
                "--output",
                str(run_dir),
                "--profile",
                "ci-mock",
                "--iterations",
                "1",
                "--seed",
                "42",
            ]
        )
        == 0
    )
    run_out = capsys.readouterr().out
    assert "Engine performance:" in run_out

    assert cli.main(["inspect", str(run_dir)]) == 0
    assert "Engine performance:" in capsys.readouterr().out
    assert cli.main(["profiles", "delete", "ci-mock"]) == 0
