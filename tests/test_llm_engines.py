# Copyright 2026 local-alphaevolve contributors.
# SPDX-License-Identifier: Apache-2.0
"""Tests for CLI, OpenAI-compatible, Mock, and Ensemble LLM engines."""

import io
import json
import os
import pathlib
import subprocess
import time
import urllib.error
import urllib.request

import pytest

from local_alphaevolve import config
from local_alphaevolve import exceptions
from local_alphaevolve import llm
from local_alphaevolve.llm import base as llm_base
from local_alphaevolve.llm import cli_engines
from local_alphaevolve.llm import ensemble
from local_alphaevolve.llm import mock_engine
from local_alphaevolve.llm import openai_engine

_SAMPLE_DIFF = (
    "<<<<<<< SEARCH\nreturn x + 1\n=======\nreturn x + 2\n>>>>>>> REPLACE"
)


def _always_429_run(command, **kwargs):
    del kwargs
    return subprocess.CompletedProcess(
        args=command,
        returncode=1,
        stdout="",
        stderr="Quota exceeded (429)",
    )


def _missing_binary_run(command, **kwargs):
    del command, kwargs
    raise FileNotFoundError("no such binary")


def test_agy_cli_build_command_all_flags():
    cfg = config.LLMBackendConfig(
        backend="agy",
        executable="/usr/local/bin/agy",
        model="gemini-3-pro",
        effort="high",
        timeout_seconds=90,
        use_json_schema=False,
        extra_args=["--temperature", "0.2"],
    )
    engine = cli_engines.AgyCLIEngine(cfg)
    cmd = engine.build_command("Mutate this code.", use_json_schema=True)

    assert cmd[:6] == [
        "/usr/local/bin/agy",
        "-p",
        "Mutate this code.",
        "--output-format",
        "json",
        "--disable-slash-commands",
    ]
    assert "--model" in cmd
    assert cmd[cmd.index("--model") + 1] == "gemini-3-pro"
    assert "--effort" in cmd
    assert cmd[cmd.index("--effort") + 1] == "high"
    assert "--print-timeout" in cmd
    assert cmd[cmd.index("--print-timeout") + 1] == "90s"
    assert "--json-schema" in cmd
    schema_arg = json.loads(cmd[cmd.index("--json-schema") + 1])
    assert schema_arg == llm_base.MUTATION_JSON_SCHEMA
    assert cmd[-2:] == ["--temperature", "0.2"]


def test_claude_and_codex_build_command_default_and_template():
    claude_cfg = config.LLMBackendConfig(
        backend="claude",
        model="claude-sonnet-4-6",
        extra_args=["--max-turns", "1"],
    )
    claude_cmd = cli_engines.ClaudeCLIEngine(claude_cfg).build_command(
        "Fix bug",
        use_json_schema=True,
    )
    assert claude_cmd[:5] == [
        "claude",
        "-p",
        "Fix bug",
        "--output-format",
        "json",
    ]
    assert claude_cmd[claude_cmd.index("--model") + 1] == "claude-sonnet-4-6"
    assert "--json-schema" in claude_cmd
    assert claude_cmd[-2:] == ["--max-turns", "1"]

    claude_tpl = config.LLMBackendConfig(
        backend="claude",
        model="opus",
        command_template=[
            "{executable}",
            "--model={model}",
            "--prompt",
            "{prompt}",
        ],
    )
    assert cli_engines.ClaudeCLIEngine(claude_tpl).build_command("hello") == [
        "claude",
        "--model=opus",
        "--prompt",
        "hello",
    ]

    codex_cfg = config.LLMBackendConfig(
        backend="codex",
        model="gpt-5-codex",
        extra_args=["--sandbox", "read-only"],
    )
    codex_cmd = cli_engines.CodexCLIEngine(codex_cfg).build_command("Optimize")
    assert codex_cmd == [
        "codex",
        "exec",
        "--json",
        "--model",
        "gpt-5-codex",
        "--sandbox",
        "read-only",
        "Optimize",
    ]

    codex_tpl = config.LLMBackendConfig(
        backend="codex",
        model="o3",
        command_template=["{executable}", "run", "-m", "{model}", "{prompt}"],
    )
    assert cli_engines.CodexCLIEngine(codex_tpl).build_command("go") == [
        "codex",
        "run",
        "-m",
        "o3",
        "go",
    ]


def test_cli_json_ndjson_structured_and_malformed_parsing():
    json_envelope = json.dumps({"result": _SAMPLE_DIFF, "cost_usd": 0.01})
    text, meta = cli_engines.extract_cli_response_text(json_envelope)
    assert text == _SAMPLE_DIFF
    assert meta["envelope_format"] == "json"
    assert meta["cost_usd"] == 0.01

    ndjson_stream = "\n".join(
        [
            json.dumps({"type": "thread.started", "id": "t1"}),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"text": _SAMPLE_DIFF},
                }
            ),
        ]
    )
    nd_text, nd_meta = cli_engines.extract_cli_response_text(ndjson_stream)
    assert nd_text == _SAMPLE_DIFF
    assert nd_meta["envelope_format"] == "ndjson"
    assert nd_meta["ndjson_event_count"] == 2

    structured_out = json.dumps(
        {
            "structured_output": {
                "rationale": "Speed up loop",
                "diff": _SAMPLE_DIFF,
            }
        }
    )
    st_text, st_meta = cli_engines.extract_cli_response_text(structured_out)
    assert st_meta["envelope_format"] == "structured_output"
    assert json.loads(st_text)["rationale"] == "Speed up loop"

    malformed = '{"broken": true\n' + _SAMPLE_DIFF
    raw_text, raw_meta = cli_engines.extract_cli_response_text(malformed)
    assert raw_meta["envelope_format"] == "plain_text"
    assert "<<<<<<< SEARCH" in raw_text


def test_cli_retry_backoff_and_isolated_temp_cwd(monkeypatch):
    project_cwd = pathlib.Path.cwd().resolve()
    recorded_cwds: list[pathlib.Path] = []
    recorded_sleeps: list[float] = []
    attempts = {"count": 0}

    def _fake_sleep(seconds: float) -> None:
        recorded_sleeps.append(seconds)

    def _fake_run(command, **kwargs):
        attempts["count"] += 1
        cwd_path = pathlib.Path(kwargs["cwd"]).resolve()
        assert cwd_path.is_dir()
        assert cwd_path != project_cwd
        assert not list(cwd_path.iterdir())
        assert kwargs.get("start_new_session") is True
        recorded_cwds.append(cwd_path)

        if attempts["count"] <= 2:
            return subprocess.CompletedProcess(
                args=command,
                returncode=1,
                stdout="",
                stderr="HTTP 429 rate limit exceeded, try again",
            )
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout=json.dumps({"result": _SAMPLE_DIFF}),
            stderr="",
        )

    monkeypatch.setattr(time, "sleep", _fake_sleep)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    cfg = config.LLMBackendConfig(
        backend="agy",
        max_retries=3,
        retry_base_delay_seconds=1.0,
        retry_max_delay_seconds=10.0,
    )
    engine = cli_engines.AgyCLIEngine(cfg, seed=7)
    payload = engine.generate("Improve code")

    assert attempts["count"] == 3
    assert len(recorded_sleeps) == 2
    assert recorded_sleeps[0] >= 1.0
    assert recorded_sleeps[1] >= 2.0
    assert "return x + 2" in payload.diff_text
    assert payload.metadata["attempts"] == 3
    for used_cwd in recorded_cwds:
        assert not used_cwd.exists()


def test_cli_exhausted_rate_limit_and_missing_binary(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    monkeypatch.setattr(subprocess, "run", _always_429_run)
    engine = cli_engines.AgyCLIEngine(
        config.LLMBackendConfig(
            backend="agy",
            max_retries=1,
            retry_base_delay_seconds=0.1,
        )
    )
    with pytest.raises(exceptions.RateLimitError):
        engine.generate("prompt")

    monkeypatch.setattr(subprocess, "run", _missing_binary_run)
    with pytest.raises(exceptions.LLMBackendError, match="not found"):
        engine.generate("prompt")


class _FakeHTTPResponse:
    """Minimal context-manager HTTP response stub for urlopen tests."""

    def __init__(self, body: str) -> None:
        self._payload = body.encode("utf-8")

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None


def test_openai_compatible_engine_request_response_and_retry(monkeypatch):
    monkeypatch.setenv("TEST_LOCAL_API_KEY", "secret-token")
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    captured_requests: list[urllib.request.Request] = []
    calls = {"n": 0}

    def _fake_urlopen(request, timeout=None):
        del timeout
        captured_requests.append(request)
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(
                url=request.full_url,
                code=429,
                msg="Too Many Requests",
                hdrs={},
                fp=io.BytesIO(b"rate limit reached"),
            )
        response_json = json.dumps(
            {
                "model": "qwen2.5-coder-32b",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "rationale": "Vectorize computation",
                                    "diff": _SAMPLE_DIFF,
                                }
                            ),
                        }
                    }
                ],
                "usage": {"total_tokens": 123},
            }
        )
        return _FakeHTTPResponse(response_json)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    cfg = config.LLMBackendConfig(
        backend="openai",
        api_base="http://127.0.0.1:8000/v1",
        api_key_env="TEST_LOCAL_API_KEY",
        model="qwen2.5-coder-32b",
        max_retries=2,
        retry_base_delay_seconds=0.1,
    )
    engine = openai_engine.OpenAICompatibleEngine(cfg, seed=3)
    payload = engine.generate("Optimize kernel", use_json_schema=True)

    assert calls["n"] == 2
    req = captured_requests[0]
    assert req.full_url == "http://127.0.0.1:8000/v1/chat/completions"
    assert req.get_header("Authorization") == "Bearer secret-token"
    sent_body = json.loads(req.data.decode("utf-8"))
    assert sent_body["model"] == "qwen2.5-coder-32b"
    assert sent_body["response_format"]["type"] == "json_schema"
    assert payload.rationale == "Vectorize computation"
    assert "return x + 2" in payload.diff_text
    assert payload.metadata["usage"]["total_tokens"] == 123


def test_ensemble_weighted_ucb1_and_state_persistence():
    m1 = mock_engine.MockLLMEngine(responses=[_SAMPLE_DIFF], name="fast")
    m2 = mock_engine.MockLLMEngine(responses=[_SAMPLE_DIFF], name="deep")
    weighted = ensemble.EnsembleLLMEngine(
        entries=[(m1, 0.2), (m2, 0.8)],
        strategy="weighted",
        seed=11,
    )
    picks = [weighted.select_engine().name for _ in range(40)]
    assert picks.count("deep") > picks.count("fast")

    arm_a = mock_engine.MockLLMEngine(responses=[_SAMPLE_DIFF], name="arm_a")
    arm_b = mock_engine.MockLLMEngine(responses=[_SAMPLE_DIFF], name="arm_b")
    bandit = ensemble.EnsembleLLMEngine(
        entries=[(arm_a, 1.0), (arm_b, 1.0)],
        strategy="ucb1",
        ucb_exploration=0.5,
        seed=5,
    )
    first = bandit.generate("p0")
    bandit.record_outcome(first.engine_name, 0.1)
    second = bandit.generate("p1")
    bandit.record_outcome(second.engine_name, 0.95)
    assert {first.engine_name, second.engine_name} == {"arm_a", "arm_b"}

    saved_state = bandit.to_state()
    restored_a = mock_engine.MockLLMEngine(
        responses=[_SAMPLE_DIFF], name="arm_a"
    )
    restored_b = mock_engine.MockLLMEngine(
        responses=[_SAMPLE_DIFF], name="arm_b"
    )
    restored = ensemble.EnsembleLLMEngine(
        entries=[(restored_a, 1.0), (restored_b, 1.0)],
        strategy="ucb1",
        ucb_exploration=0.5,
        seed=999,
    )
    restored.load_state(saved_state)

    for step in range(6):
        orig_out = bandit.generate(f"q{step}")
        rest_out = restored.generate(f"q{step}")
        assert orig_out.engine_name == rest_out.engine_name
        assert (
            orig_out.metadata["call_index"] == rest_out.metadata["call_index"]
        )
        reward = 0.95 if orig_out.engine_name == second.engine_name else 0.1
        bandit.record_outcome(orig_out.engine_name, reward)
        restored.record_outcome(rest_out.engine_name, reward)

    assert bandit.get_bandit_stats() == restored.get_bandit_stats()
    assert (
        bandit.get_bandit_stats()[second.engine_name]["count"]
        > bandit.get_bandit_stats()[first.engine_name]["count"]
    )


def test_create_engine_builds_single_or_ensemble():
    single_cfg = config.TaskConfig(
        name="t",
        problem_description="desc",
        llm=config.LLMBackendConfig(backend="mock", mock_responses=["hi"]),
    )
    single_eng = llm.create_engine(single_cfg, seed=1)
    assert isinstance(single_eng, mock_engine.MockLLMEngine)

    ens_cfg = config.TaskConfig(
        name="t",
        problem_description="desc",
        llm_ensemble=[
            config.LLMBackendConfig(
                backend="mock", name="m1", weight=1.0, mock_responses=["a"]
            ),
            config.LLMBackendConfig(
                backend="mock", name="m2", weight=2.0, mock_responses=["b"]
            ),
        ],
        evolution=config.EvolutionConfig(ensemble_strategy="ucb1"),
    )
    ens_eng = llm.create_engine(ens_cfg, seed=2)
    assert isinstance(ens_eng, ensemble.EnsembleLLMEngine)
    assert ens_eng.strategy == "ucb1"
    assert os.environ.get("TEST_LOCAL_API_KEY") is None
