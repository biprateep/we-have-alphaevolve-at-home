# Copyright 2026 local-alphaevolve contributors.
# SPDX-License-Identifier: Apache-2.0
"""Tests for SubprocessEvaluator contracts, timeouts, isolation, and envs."""

import math
import os
import pathlib
import stat
import sys
import time

from local_alphaevolve import config
from local_alphaevolve import evaluator


def _write_script(path: pathlib.Path, content: str) -> pathlib.Path:
    """Writes a UTF-8 Python script to disk and returns its path."""
    path.write_text(content, encoding="utf-8")
    return path


def test_function_mode_evaluator_contract(tmp_path):
    eval_script = _write_script(
        tmp_path / "evaluator.py",
        (
            "import importlib.util\n"
            "\n"
            "def evaluate(program_path: str) -> dict:\n"
            "    spec = importlib.util.spec_from_file_location(\n"
            '        "cand", program_path\n'
            "    )\n"
            "    mod = importlib.util.module_from_spec(spec)\n"
            "    spec.loader.exec_module(mod)\n"
            "    val = float(mod.answer())\n"
            "    return {\n"
            '        "passed": True,\n'
            '        "score": val,\n'
            '        "metrics": {"answer": val, "ok": True},\n'
            '        "features": {"scale": val / 10.0},\n'
            '        "diagnostics": f"computed={val}",\n'
            "    }\n"
        ),
    )
    cfg = config.EvaluatorConfig(
        evaluator_path=str(eval_script),
        mode="function",
        timeout_seconds=10.0,
    )
    runner = evaluator.SubprocessEvaluator(cfg, task_dir=tmp_path)
    result = runner.evaluate("def answer() -> int:\n    return 7\n")
    assert result.passed is True
    assert result.score == 7.0
    assert result.metrics["answer"] == 7.0
    assert result.metrics["ok"] is True
    assert result.features["scale"] == 0.7
    assert "computed=7.0" in result.diagnostics
    assert result.runtime_seconds > 0.0


def test_cli_mode_and_auto_fallback_evaluator(tmp_path):
    eval_script = _write_script(
        tmp_path / "cli_eval.py",
        (
            "import json\n"
            "import pathlib\n"
            "import sys\n"
            "\n"
            'print("starting cli evaluation")\n'
            "code = pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')\n"
            "length = float(len(code))\n"
            "print(json.dumps({\n"
            '    "passed": True,\n'
            '    "score": length,\n'
            '    "metrics": {"chars": length},\n'
            "}))\n"
        ),
    )
    for mode in ("cli", "auto"):
        cfg = config.EvaluatorConfig(
            evaluator_path=str(eval_script),
            mode=mode,
            timeout_seconds=10.0,
        )
        runner = evaluator.SubprocessEvaluator(cfg, task_dir=tmp_path)
        result = runner.evaluate("x = 123\n")
        assert result.passed is True
        assert result.score == 8.0
        assert result.metrics["chars"] == 8.0
        assert "starting cli evaluation" in result.diagnostics


def test_deepmind_scores_to_maximize_compatibility(tmp_path):
    eval_script = _write_script(
        tmp_path / "dm_eval.py",
        (
            "def evaluate(program_path: str) -> dict:\n"
            "    del program_path\n"
            "    return {\n"
            '        "scores_to_maximize": {\n'
            '            "combined_score": 2.45,\n'
            '            "validity": 1.0,\n'
            "        },\n"
            '        "output_artifacts": "packed 16 circles cleanly",\n'
            "    }\n"
        ),
    )
    cfg = config.EvaluatorConfig(
        evaluator_path=str(eval_script),
        mode="auto",
        timeout_seconds=10.0,
    )
    runner = evaluator.SubprocessEvaluator(cfg, task_dir=tmp_path)
    result = runner.evaluate("x = 1\n")
    assert result.passed is True
    assert result.score == 2.45
    assert result.metrics["combined_score"] == 2.45
    assert result.metrics["validity"] == 1.0
    assert "packed 16 circles cleanly" in result.diagnostics


def _pid_is_alive(pid: int) -> bool:
    """Returns True if a process ID is still alive and not a zombie."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat_path = pathlib.Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        content = stat_path.read_text(encoding="utf-8", errors="replace")
        rparen = content.rfind(")")
        if rparen != -1:
            fields = content[rparen + 2 :].split()
            if fields and fields[0] == "Z":
                return False
    return True


def test_timeout_kills_process_group_including_grandchild(tmp_path):
    pid_file = tmp_path / "child.pid"
    eval_script = _write_script(
        tmp_path / "hanging_eval.py",
        (
            "import pathlib\n"
            "import subprocess\n"
            "import sys\n"
            "import time\n"
            "\n"
            "def evaluate(program_path: str) -> dict:\n"
            "    del program_path\n"
            "    child = subprocess.Popen(\n"
            '        [sys.executable, "-c", "import time; time.sleep(60)"]\n'
            "    )\n"
            f"    pathlib.Path({str(pid_file)!r}).write_text(\n"
            '        str(child.pid), encoding="utf-8"\n'
            "    )\n"
            "    time.sleep(60)\n"
            '    return {"passed": True, "score": 1.0}\n'
        ),
    )
    cfg = config.EvaluatorConfig(
        evaluator_path=str(eval_script),
        mode="function",
        timeout_seconds=0.6,
    )
    runner = evaluator.SubprocessEvaluator(cfg, task_dir=tmp_path)
    start = time.monotonic()
    result = runner.evaluate("x = 1\n")
    elapsed = time.monotonic() - start

    assert result.passed is False
    assert math.isinf(result.score) and result.score < 0
    assert result.error is not None
    assert "timed out" in result.error.lower()
    assert elapsed < 5.0

    assert pid_file.exists()
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and _pid_is_alive(child_pid):
        time.sleep(0.05)
    assert not _pid_is_alive(child_pid)


def test_crash_exception_and_invalid_json_isolation(tmp_path):
    crashing_eval = _write_script(
        tmp_path / "crash_eval.py",
        (
            "def evaluate(program_path: str) -> dict:\n"
            "    del program_path\n"
            '    raise RuntimeError("synthetic boom")\n'
        ),
    )
    crash_runner = evaluator.SubprocessEvaluator(
        config.EvaluatorConfig(
            evaluator_path=str(crashing_eval),
            mode="function",
            timeout_seconds=10.0,
        ),
        task_dir=tmp_path,
    )
    crash_result = crash_runner.evaluate("x = 1\n")
    assert crash_result.passed is False
    assert crash_result.score == float("-inf")
    assert "synthetic boom" in crash_result.diagnostics

    bad_json_eval = _write_script(
        tmp_path / "bad_json_eval.py",
        'print("not valid json at all")\n',
    )
    bad_json_runner = evaluator.SubprocessEvaluator(
        config.EvaluatorConfig(
            evaluator_path=str(bad_json_eval),
            mode="cli",
            timeout_seconds=10.0,
        ),
        task_dir=tmp_path,
    )
    bad_json_result = bad_json_runner.evaluate("x = 1\n")
    assert bad_json_result.passed is False
    assert bad_json_result.score == float("-inf")
    assert bad_json_result.error is not None
    assert "json" in bad_json_result.error.lower()

    missing_runner = evaluator.SubprocessEvaluator(
        config.EvaluatorConfig(
            evaluator_path=str(tmp_path / "does_not_exist.py"),
            mode="auto",
            timeout_seconds=5.0,
        ),
        task_dir=tmp_path,
    )
    missing_result = missing_runner.evaluate("x = 1\n")
    assert missing_result.passed is False
    assert missing_result.error is not None
    assert "not found" in missing_result.error.lower()


def test_custom_python_bin_and_per_worker_envs(tmp_path):
    wrapper_py = tmp_path / "custom_python.sh"
    wrapper_py.write_text(
        (
            "#!/usr/bin/env bash\n"
            'export CUSTOM_PYTHON_WRAPPER="used"\n'
            f'exec "{sys.executable}" "$@"\n'
        ),
        encoding="utf-8",
    )
    wrapper_py.chmod(wrapper_py.stat().st_mode | stat.S_IXUSR)

    env_eval = _write_script(
        tmp_path / "env_eval.py",
        (
            "import os\n"
            "\n"
            "def evaluate(program_path: str) -> dict:\n"
            "    del program_path\n"
            '    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")\n'
            '    shared = os.environ.get("SHARED_ENV_KEY", "unset")\n'
            '    wrapped = os.environ.get("CUSTOM_PYTHON_WRAPPER", "unset")\n'
            "    return {\n"
            '        "passed": True,\n'
            '        "score": float(int(gpu)) if gpu.isdigit() else -1.0,\n'
            '        "diagnostics": f"gpu={gpu};shared={shared};'
            'wrapped={wrapped}",\n'
            "    }\n"
        ),
    )
    cfg = config.EvaluatorConfig(
        evaluator_path=str(env_eval),
        mode="function",
        python_bin=str(wrapper_py),
        timeout_seconds=10.0,
        env={"SHARED_ENV_KEY": "alpha"},
        worker_envs=[
            {"CUDA_VISIBLE_DEVICES": "0"},
            {"CUDA_VISIBLE_DEVICES": "3"},
        ],
    )
    runner = evaluator.SubprocessEvaluator(cfg, task_dir=tmp_path)

    res0 = runner.evaluate("x = 0\n", worker_index=0)
    res1 = runner.evaluate("x = 1\n", worker_index=1)
    res2 = runner.evaluate("x = 2\n", worker_index=2)

    assert res0.passed is True
    assert res0.score == 0.0
    assert "gpu=0;shared=alpha;wrapped=used" in res0.diagnostics

    assert res1.passed is True
    assert res1.score == 3.0
    assert "gpu=3;shared=alpha;wrapped=used" in res1.diagnostics

    assert res2.passed is True
    assert res2.score == 0.0
    assert "gpu=0;shared=alpha;wrapped=used" in res2.diagnostics
