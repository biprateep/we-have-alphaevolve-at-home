# Copyright 2026 local-alphaevolve contributors.
# SPDX-License-Identifier: Apache-2.0
"""Verification tests for the 9-benchmark suite under benchmarks/."""

import math
import pathlib

import pytest

from local_alphaevolve import cli
from local_alphaevolve import config
from local_alphaevolve import evaluator
from local_alphaevolve import models
from local_alphaevolve import patching
from local_alphaevolve import storage

_BENCHMARKS_ROOT = pathlib.Path(__file__).resolve().parent.parent / "benchmarks"

_CPU_BENCHMARKS: tuple[str, ...] = (
    "circle_packing_26",
    "heilbronn_triangle_11",
    "max_min_ratio_16",
    "first_autocorrelation",
    "cap_set_8",
    "weibull_bin_packing",
    "multimodal_optimization",
    "moe_expert_placement",
)
_GPU_BENCHMARK = "triton_fused_rmsnorm_swiglu"
_ALL_BENCHMARKS: tuple[str, ...] = (*_CPU_BENCHMARKS, _GPU_BENCHMARK)


@pytest.mark.parametrize("benchmark_name", _ALL_BENCHMARKS)
def test_benchmark_config_and_evolve_markers(benchmark_name):
    bench_dir = _BENCHMARKS_ROOT / benchmark_name
    assert bench_dir.is_dir()

    task_cfg = config.load_task_config(bench_dir)
    assert task_cfg.name
    assert task_cfg.problem_description.strip()

    seed_path = pathlib.Path(task_cfg.seed_program_path)
    eval_path = pathlib.Path(task_cfg.evaluator.evaluator_path)
    assert seed_path.is_file()
    assert eval_path.is_file()

    seed_code = seed_path.read_text(encoding="utf-8")
    blocks = patching.parse_evolve_blocks(
        seed_code,
        evolve_entire_file=task_cfg.evolution.evolve_entire_file,
    )
    assert any(block.is_mutable for block in blocks)
    patching.validate_python_syntax(seed_code, filename=str(seed_path))

    raw_yaml = (bench_dir / "config.yaml").read_text(encoding="utf-8")
    assert "/home/" not in raw_yaml
    assert "/Users/" not in raw_yaml


@pytest.mark.parametrize("benchmark_name", _CPU_BENCHMARKS)
def test_cpu_benchmark_seed_and_mock_evolution_improves(
    benchmark_name,
    tmp_path,
):
    bench_dir = _BENCHMARKS_ROOT / benchmark_name
    run_dir = tmp_path / benchmark_name

    exit_code = cli.main(
        [
            "run",
            "--task",
            str(bench_dir),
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

    run_store = storage.RunStorage(run_dir)
    traces = run_store.read_traces()
    assert len(traces) == 3

    seed_eval = traces[0].eval_result
    assert traces[0].status == "seed"
    assert seed_eval is not None
    assert seed_eval.passed is True
    assert math.isfinite(seed_eval.score)

    passing_scores = [
        rec.eval_result.score
        for rec in traces[1:]
        if rec.eval_result is not None and rec.eval_result.passed
    ]
    assert passing_scores
    assert max(passing_scores) > seed_eval.score


def test_gpu_benchmark_graceful_eval_and_mock_mutation():
    bench_dir = _BENCHMARKS_ROOT / _GPU_BENCHMARK
    task_cfg = config.load_task_config(bench_dir)
    assert task_cfg.evaluator.python_bin is None
    assert task_cfg.evaluator.worker_envs

    seed_code = pathlib.Path(task_cfg.seed_program_path).read_text(
        encoding="utf-8"
    )
    runner = evaluator.SubprocessEvaluator(
        task_cfg.evaluator,
        task_dir=bench_dir,
    )
    result = runner.evaluate(seed_code, worker_index=0)
    assert isinstance(result, models.EvalResult)
    if result.passed:
        assert math.isfinite(result.score)
    else:
        assert result.score == float("-inf")
        assert result.error == "missing_gpu_deps"
        assert "python_bin" in result.diagnostics

    assert task_cfg.llm.mock_responses
    mutated, _ = patching.apply_mutation(
        seed_code,
        models.MutationPayload(raw_text=task_cfg.llm.mock_responses[0]),
    )
    patching.validate_python_syntax(mutated)
