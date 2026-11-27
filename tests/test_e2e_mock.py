# Copyright 2026 local-alphaevolve contributors.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end mock CLI tests for example tasks, resume, and inspect."""

import pathlib

from local_alphaevolve import cli
from local_alphaevolve import storage

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_cli_bin_packing_mock_run_resume_and_inspect(tmp_path, capsys):
    task_dir = _REPO_ROOT / "examples" / "bin_packing"
    run_dir = tmp_path / "bin_packing_run"

    exit_code = cli.main(
        [
            "run",
            "--task",
            str(task_dir),
            "--output",
            str(run_dir),
            "--backend",
            "mock",
            "--iterations",
            "2",
            "--seed",
            "42",
        ]
    )
    assert exit_code == 0
    run_out = capsys.readouterr().out
    assert "Task: online_bin_packing" in run_out
    assert "Iterations: 2/2" in run_out

    run_store = storage.RunStorage(run_dir)
    traces_part1 = run_store.read_traces()
    assert len(traces_part1) == 3
    assert traces_part1[0].status == "seed"
    assert traces_part1[0].eval_result is not None
    assert traces_part1[0].eval_result.passed is True
    seed_score = traces_part1[0].eval_result.score
    assert (run_dir / "best_program.py").is_file()
    assert (run_dir / "checkpoint.json").is_file()
    assert (run_dir / "task_config.json").is_file()

    resume_code = cli.main(
        [
            "run",
            "--resume",
            str(run_dir),
            "--extra-iterations",
            "2",
        ]
    )
    assert resume_code == 0
    resume_out = capsys.readouterr().out
    assert "Iterations: 4/4" in resume_out

    traces_part2 = run_store.read_traces()
    assert len(traces_part2) == 5
    accepted_scores = [
        rec.eval_result.score
        for rec in traces_part2
        if rec.eval_result is not None and rec.eval_result.passed
    ]
    assert max(accepted_scores) > seed_score

    inspect_code = cli.main(["inspect", str(run_dir)])
    assert inspect_code == 0
    inspect_out = capsys.readouterr().out
    assert "Task: online_bin_packing" in inspect_out
    assert "Iterations: 4/4" in inspect_out
    assert "Best program path:" in inspect_out
    assert str(run_dir / "best_program.py") in inspect_out


def test_cli_circle_packing_seed_and_mock_evolution(tmp_path, capsys):
    task_dir = _REPO_ROOT / "examples" / "circle_packing"
    run_dir = tmp_path / "circle_packing_run"

    exit_code = cli.main(
        [
            "run",
            "--task",
            str(task_dir),
            "--output",
            str(run_dir),
            "--backend",
            "mock",
            "--iterations",
            "1",
            "--seed",
            "42",
        ]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Task: circle_packing_16" in out
    assert "Iterations: 1/1" in out

    run_store = storage.RunStorage(run_dir)
    traces = run_store.read_traces()
    assert len(traces) == 2
    assert traces[0].status == "seed"
    assert traces[0].eval_result is not None
    assert traces[0].eval_result.passed is True
    assert traces[1].eval_result is not None
    assert traces[1].eval_result.passed is True
    assert traces[1].eval_result.score > traces[0].eval_result.score

    inspect_code = cli.main(["inspect", str(run_dir)])
    assert inspect_code == 0
    inspect_out = capsys.readouterr().out
    assert "Task: circle_packing_16" in inspect_out
    assert "Iterations: 1/1" in inspect_out
