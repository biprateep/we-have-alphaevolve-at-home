# Copyright 2026 local-alphaevolve contributors.
# SPDX-License-Identifier: Apache-2.0
"""Tests for flexible budgets, signal interruption, and ensemble routing."""

from collections.abc import Mapping
import os
import pathlib
import signal
import time
from typing import Any

import pytest

from local_alphaevolve import cli
from local_alphaevolve import config
from local_alphaevolve import controller
from local_alphaevolve import models
from local_alphaevolve import storage
from local_alphaevolve.llm import base as llm_base
from local_alphaevolve.llm import ensemble
from local_alphaevolve.llm import mock_engine

_DIFF = "<<<<<<< SEARCH\nreturn x + 1\n=======\nreturn x + 2\n>>>>>>> REPLACE"


def _write_score_task(
    task_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Writes a tiny deterministic score task and returns seed/eval paths."""
    task_dir.mkdir(parents=True, exist_ok=True)
    seed_file = task_dir / "seed_program.py"
    seed_file.write_text(
        (
            "# EVOLVE-BLOCK-START\n"
            "def score_value() -> float:\n"
            "    return 1.0\n"
            "# EVOLVE-BLOCK-END\n"
        ),
        encoding="utf-8",
    )
    eval_file = task_dir / "evaluator.py"
    eval_file.write_text(
        (
            "import importlib.util\n"
            "\n"
            "def evaluate(program_path: str) -> dict:\n"
            "    spec = importlib.util.spec_from_file_location(\n"
            '        "cand", program_path\n'
            "    )\n"
            "    mod = importlib.util.module_from_spec(spec)\n"
            "    spec.loader.exec_module(mod)\n"
            "    val = float(mod.score_value())\n"
            "    return {\n"
            '        "passed": True,\n'
            '        "score": val,\n'
            '        "metrics": {"val": val},\n'
            '        "features": {"val": val},\n'
            '        "diagnostics": f"val={val:.2f}",\n'
            "    }\n"
        ),
        encoding="utf-8",
    )
    return seed_file, eval_file


def _code_response(value: float) -> str:
    """Returns a fenced replacement response setting ``score_value()``."""
    return (
        f"Set value to {value}.\n```python\n"
        f"def score_value() -> float:\n"
        f"    return {value}\n```"
    )


def _build_task_config(
    task_dir: pathlib.Path,
    responses: list[str],
    evolution_cfg: config.EvolutionConfig,
    ensemble_cfgs: list[config.LLMBackendConfig] | None = None,
) -> config.TaskConfig:
    """Constructs a TaskConfig for budget and routing controller tests."""
    seed_file, eval_file = _write_score_task(task_dir)
    return config.TaskConfig(
        name="budget_routing_task",
        problem_description="Maximize score_value().",
        seed_program_path=str(seed_file),
        task_dir=str(task_dir),
        llm=config.LLMBackendConfig(backend="mock", mock_responses=responses),
        llm_ensemble=ensemble_cfgs or [],
        archive=config.ArchiveConfig(num_islands=2, island_capacity=16),
        evaluator=config.EvaluatorConfig(
            evaluator_path=str(eval_file),
            mode="function",
            timeout_seconds=10.0,
        ),
        evolution=evolution_cfg,
    )


def _strip_volatile_archive(state: Mapping[str, Any]) -> dict[str, Any]:
    """Strips wall-clock fields from archive state for exact comparison."""
    cleaned = dict(state)
    programs: list[dict[str, Any]] = []
    for prog in state["programs"]:
        entry = dict(prog)
        entry["created_at"] = ""
        eval_entry = dict(entry["eval_result"])
        eval_entry["runtime_seconds"] = 0.0
        entry["eval_result"] = eval_entry
        programs.append(entry)
    cleaned["programs"] = programs
    return cleaned


def test_parse_duration_seconds_valid_and_invalid():
    assert cli.parse_duration_seconds("30s") == 30.0
    assert cli.parse_duration_seconds("2m") == 120.0
    assert cli.parse_duration_seconds("1.5h") == 5400.0
    assert cli.parse_duration_seconds("1d") == 86400.0
    assert cli.parse_duration_seconds("45") == 45.0
    assert cli.parse_duration_seconds("0.5") == 0.5

    for bad in ("0", "-5s", "10x", "abc", ""):
        with pytest.raises(ValueError):
            cli.parse_duration_seconds(bad)


def test_unlimited_iterations_with_target_score_stop(tmp_path):
    responses = [_code_response(2.0), _code_response(5.0), _code_response(9.0)]
    cfg = _build_task_config(
        tmp_path / "task",
        responses=responses,
        evolution_cfg=config.EvolutionConfig(
            max_iterations=None,
            target_score=5.0,
            seed=7,
        ),
    )
    ctrl = controller.EvolutionController(cfg, tmp_path / "run")
    best = ctrl.run()
    summary = ctrl.get_summary()

    assert best is not None
    assert best.eval_result.score == 5.0
    assert ctrl.completed_iterations == 2
    assert summary["stop_reason"] == "target_score"
    assert summary["max_iterations"] is None


def test_max_stagnant_iterations_early_stop(tmp_path):
    responses = [
        _code_response(0.5),
        _code_response(0.8),
        _code_response(9.0),
    ]
    cfg = _build_task_config(
        tmp_path / "task",
        responses=responses,
        evolution_cfg=config.EvolutionConfig(
            max_iterations=None,
            max_stagnant_iterations=2,
            seed=11,
        ),
    )
    ctrl = controller.EvolutionController(cfg, tmp_path / "run")
    ctrl.run()
    summary = ctrl.get_summary()

    assert ctrl.completed_iterations == 2
    assert summary["stop_reason"] == "max_stagnant_iterations"
    assert summary["stagnant_iterations"] == 2


class _SlowMockEngine(mock_engine.MockLLMEngine):
    """Mock engine that sleeps briefly per call to trigger wall-time budget."""

    def generate(
        self,
        prompt: str,
        use_json_schema: bool = False,
    ) -> models.MutationPayload:
        time.sleep(0.12)
        return super().generate(prompt, use_json_schema=use_json_schema)


def test_max_wall_time_seconds_stop(tmp_path):
    responses = [_code_response(float(idx)) for idx in range(2, 12)]
    cfg = _build_task_config(
        tmp_path / "task",
        responses=responses,
        evolution_cfg=config.EvolutionConfig(
            max_iterations=None,
            max_wall_time_seconds=0.25,
            seed=5,
        ),
    )
    engine = _SlowMockEngine(responses=responses, name="slow_mock")
    ctrl = controller.EvolutionController(cfg, tmp_path / "run", engine=engine)
    ctrl.run()
    summary = ctrl.get_summary()

    assert summary["stop_reason"] == "max_wall_time"
    assert 1 <= ctrl.completed_iterations < 10
    assert summary["elapsed_wall_time_seconds"] >= 0.25


class _SigintMockEngine(mock_engine.MockLLMEngine):
    """Mock engine that sends SIGINT to the current process on one call."""

    def __init__(
        self,
        responses: list[str],
        interrupt_on_call: int,
    ) -> None:
        super().__init__(responses=responses, name="sigint_mock")
        self._interrupt_on_call = interrupt_on_call

    def generate(
        self,
        prompt: str,
        use_json_schema: bool = False,
    ) -> models.MutationPayload:
        payload = super().generate(prompt, use_json_schema=use_json_schema)
        if self.call_index == self._interrupt_on_call:
            os.kill(os.getpid(), signal.SIGINT)
        return payload


def test_sigint_clean_checkpoint_and_resume(tmp_path):
    responses = [
        _code_response(2.0),
        _code_response(3.0),
        _code_response(4.0),
        _code_response(5.0),
    ]
    cfg = _build_task_config(
        tmp_path / "task",
        responses=responses,
        evolution_cfg=config.EvolutionConfig(max_iterations=4, seed=19),
    )
    run_dir = tmp_path / "sigint_run"
    interrupting_engine = _SigintMockEngine(responses, interrupt_on_call=2)
    ctrl = controller.EvolutionController(
        cfg, run_dir, engine=interrupting_engine
    )
    part1_best = ctrl.run()

    assert part1_best is not None
    assert part1_best.eval_result.score == 3.0
    assert ctrl.completed_iterations == 2
    assert ctrl.get_summary()["stop_reason"] == "interrupted"

    resumed_engine = mock_engine.MockLLMEngine(
        responses=responses,
        name="sigint_mock",
    )
    resumed = controller.EvolutionController.resume(
        run_dir,
        engine=resumed_engine,
    )
    final_best = resumed.run()
    assert final_best is not None
    assert final_best.eval_result.score == 5.0
    assert resumed.completed_iterations == 4
    assert resumed.get_summary()["stop_reason"] == "max_iterations"


def test_cli_unlimited_and_inspect_stopping_fields(tmp_path, capsys):
    bench_dir = (
        pathlib.Path(__file__).resolve().parent.parent
        / "examples"
        / "bin_packing"
    )
    run_dir = tmp_path / "cli_budget_run"

    code = cli.main(
        [
            "run",
            "--task",
            str(bench_dir),
            "--output",
            str(run_dir),
            "--backend",
            "mock",
            "--unlimited",
            "--target-score",
            "0.915",
            "--max-time",
            "2m",
            "--max-stagnant",
            "5",
            "--seed",
            "42",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Iterations: 1/unlimited" in out
    assert "Stop reason: target_score" in out

    inspect_code = cli.main(["inspect", str(run_dir)])
    assert inspect_code == 0
    inspect_out = capsys.readouterr().out
    assert "Stop reason: target_score" in inspect_out
    assert "Stagnant iterations: 0" in inspect_out
    assert "Elapsed time:" in inspect_out


def test_discounted_ucb_cost_preference_and_nonstationary_decay():
    cheap = mock_engine.MockLLMEngine(responses=[_DIFF], name="cheap")
    pricey = mock_engine.MockLLMEngine(responses=[_DIFF], name="pricey")
    cost_router = ensemble.EnsembleLLMEngine(
        entries=[
            ensemble.EnsembleArm(
                engine=pricey, weight=1.0, tier="frontier", cost_weight=4.0
            ),
            ensemble.EnsembleArm(
                engine=cheap, weight=1.0, tier="fast", cost_weight=1.0
            ),
        ],
        strategy="discounted_ucb",
        ucb_exploration=0.2,
        ucb_discount=0.9,
        seed=3,
    )
    assert cost_router.select_engine().name == "cheap"
    cost_router.record_outcome("cheap", 0.8)
    assert cost_router.select_engine().name == "pricey"
    cost_router.record_outcome("pricey", 0.8)
    assert cost_router.select_engine().name == "cheap"

    arm_a = mock_engine.MockLLMEngine(responses=[_DIFF], name="arm_a")
    arm_b = mock_engine.MockLLMEngine(responses=[_DIFF], name="arm_b")
    adaptive = ensemble.EnsembleLLMEngine(
        entries=[
            ensemble.EnsembleArm(engine=arm_a, weight=1.0, cost_weight=1.0),
            ensemble.EnsembleArm(engine=arm_b, weight=1.0, cost_weight=1.0),
        ],
        strategy="discounted_ucb",
        ucb_exploration=0.1,
        ucb_discount=0.6,
        seed=4,
    )
    for _ in range(5):
        adaptive.record_outcome("arm_a", 1.0)
        adaptive.record_outcome("arm_b", 0.1)
    assert adaptive.select_engine().name == "arm_a"

    for _ in range(8):
        adaptive.record_outcome("arm_a", 0.05)
        adaptive.record_outcome("arm_b", 0.95)
    assert adaptive.select_engine().name == "arm_b"


def test_tiered_routing_escalation_cadence_and_fallback():
    fast = mock_engine.MockLLMEngine(responses=[_DIFF], name="fast_arm")
    med = mock_engine.MockLLMEngine(responses=[_DIFF], name="med_arm")
    front = mock_engine.MockLLMEngine(responses=[_DIFF], name="front_arm")
    router = ensemble.EnsembleLLMEngine(
        entries=[
            ensemble.EnsembleArm(engine=fast, tier="fast", cost_weight=1.0),
            ensemble.EnsembleArm(engine=med, tier="medium", cost_weight=2.0),
            ensemble.EnsembleArm(
                engine=front, tier="frontier", cost_weight=5.0
            ),
        ],
        strategy="tiered",
        stagnation_escalation_steps=3,
        frontier_cadence=10,
    )

    router.set_routing_context(
        llm_base.RoutingContext(iteration=1, stagnant_iterations=0)
    )
    assert router.select_engine().name == "fast_arm"

    router.set_routing_context(
        llm_base.RoutingContext(iteration=4, stagnant_iterations=3)
    )
    assert router.select_engine().name == "med_arm"

    router.set_routing_context(
        llm_base.RoutingContext(iteration=7, stagnant_iterations=6)
    )
    assert router.select_engine().name == "front_arm"

    router.set_routing_context(
        llm_base.RoutingContext(iteration=2, recent_failure_streak=2)
    )
    assert router.select_engine().name == "med_arm"

    router.set_routing_context(
        llm_base.RoutingContext(iteration=3, recent_failure_streak=3)
    )
    assert router.select_engine().name == "front_arm"

    router.set_routing_context(
        llm_base.RoutingContext(iteration=10, stagnant_iterations=0)
    )
    assert router.select_engine().name == "front_arm"

    fallback_router = ensemble.EnsembleLLMEngine(
        entries=[
            ensemble.EnsembleArm(engine=fast, tier="fast"),
            ensemble.EnsembleArm(engine=front, tier="frontier"),
        ],
        strategy="tiered",
        stagnation_escalation_steps=2,
        frontier_cadence=0,
    )
    fallback_router.set_routing_context(
        llm_base.RoutingContext(iteration=3, stagnant_iterations=2)
    )
    assert fallback_router.select_engine().name == "front_arm"


@pytest.mark.parametrize("strategy", ("discounted_ucb", "tiered"))
def test_exact_resume_equivalence_for_new_routing_strategies(
    strategy,
    tmp_path,
):
    task_dir = tmp_path / f"task_{strategy}"
    ensemble_cfgs = [
        config.LLMBackendConfig(
            backend="mock",
            name="fast_arm",
            tier="fast",
            cost_weight=1.0,
            weight=2.0,
            mock_responses=[
                _code_response(2.0),
                _code_response(1.5),
                _code_response(2.5),
            ],
        ),
        config.LLMBackendConfig(
            backend="mock",
            name="med_arm",
            tier="medium",
            cost_weight=2.0,
            weight=1.5,
            mock_responses=[
                _code_response(3.0),
                _code_response(2.8),
                _code_response(4.0),
            ],
        ),
        config.LLMBackendConfig(
            backend="mock",
            name="front_arm",
            tier="frontier",
            cost_weight=4.0,
            weight=1.0,
            mock_responses=[
                _code_response(5.0),
                _code_response(6.0),
            ],
        ),
    ]

    def _make_cfg(max_iters: int) -> config.TaskConfig:
        return _build_task_config(
            task_dir,
            responses=[],
            ensemble_cfgs=ensemble_cfgs,
            evolution_cfg=config.EvolutionConfig(
                max_iterations=max_iters,
                seed=77,
                ensemble_strategy=strategy,
                ucb_discount=0.85,
                stagnation_escalation_steps=1,
                frontier_cadence=3,
            ),
        )

    straight_dir = tmp_path / f"straight_{strategy}"
    controller.EvolutionController(_make_cfg(6), straight_dir).run()

    split_dir = tmp_path / f"split_{strategy}"
    controller.EvolutionController(_make_cfg(3), split_dir).run()
    controller.EvolutionController.resume(
        split_dir,
        additional_iterations=3,
    ).run()

    assert (straight_dir / "best_program.py").read_text(encoding="utf-8") == (
        split_dir / "best_program.py"
    ).read_text(encoding="utf-8")

    straight_store = storage.RunStorage(straight_dir)
    split_store = storage.RunStorage(split_dir)
    straight_rows = [
        (r.iteration, r.status, r.engine_name, r.candidate_id)
        for r in straight_store.read_traces()
    ]
    split_rows = [
        (r.iteration, r.status, r.engine_name, r.candidate_id)
        for r in split_store.read_traces()
    ]
    assert straight_rows == split_rows

    straight_ckpt = straight_store.load_checkpoint()
    split_ckpt = split_store.load_checkpoint()
    assert straight_ckpt is not None
    assert split_ckpt is not None
    assert straight_ckpt["engine_state"] == split_ckpt["engine_state"]
    assert _strip_volatile_archive(
        straight_ckpt["archive_state"]
    ) == _strip_volatile_archive(split_ckpt["archive_state"])
