# Copyright 2026 local-alphaevolve contributors.
# SPDX-License-Identifier: Apache-2.0
"""Tests for ProgramArchive mechanisms and exact checkpoint resume."""

from collections.abc import Mapping
import pathlib
from typing import Any

from local_alphaevolve import archive
from local_alphaevolve import config
from local_alphaevolve import controller
from local_alphaevolve import models
from local_alphaevolve import storage


def _make_candidate(
    program_id: str,
    code: str,
    score: float,
    island_id: int = 0,
    metrics: dict[str, float | bool] | None = None,
    features: dict[str, float] | None = None,
) -> models.ProgramCandidate:
    """Creates a passing ProgramCandidate for archive unit tests."""
    return models.ProgramCandidate(
        program_id=program_id,
        code=code,
        eval_result=models.EvalResult(
            passed=True,
            score=score,
            metrics=metrics or {"score": score},
            features=features or {},
        ),
        island_id=island_id,
    )


def test_island_capacity_elitism_and_deduplication():
    cfg = config.ArchiveConfig(
        num_islands=2,
        island_capacity=3,
        num_elites=2,
        migration_interval=100,
    )
    prog_archive = archive.ProgramArchive(cfg, seed=7)

    assert prog_archive.add(_make_candidate("p1", "x = 1\n", 1.0, island_id=0))
    assert not prog_archive.add(
        _make_candidate("p1_dup", "x = 1\n", 9.0, island_id=0)
    )
    assert prog_archive.add(_make_candidate("p2", "x = 2\n", 5.0, island_id=0))
    assert prog_archive.add(_make_candidate("p3", "x = 3\n", 3.0, island_id=0))
    assert prog_archive.add(_make_candidate("p4", "x = 4\n", 4.0, island_id=0))

    island0_ids = {
        cand.program_id for cand in prog_archive.get_island_candidates(0)
    }
    assert len(island0_ids) == 3
    assert {"p2", "p4"}.issubset(island0_ids)
    assert "p1" not in island0_ids
    best = prog_archive.get_best()
    assert best is not None
    assert best.program_id == "p2"


def test_map_elites_cell_diversity_and_replacement():
    cfg = config.ArchiveConfig(
        num_islands=1,
        island_capacity=10,
        migration_interval=100,
        feature_bins={"complexity": (0.0, 10.0, 2), "speed": (0.0, 1.0, 2)},
    )
    prog_archive = archive.ProgramArchive(cfg, seed=3)

    prog_archive.add(
        _make_candidate(
            "cell_00_low",
            "a = 1\n",
            score=1.0,
            features={"complexity": 1.0, "speed": 0.1},
        )
    )
    prog_archive.add(
        _make_candidate(
            "cell_00_high",
            "a = 2\n",
            score=2.5,
            features={"complexity": 2.0, "speed": 0.2},
        )
    )
    prog_archive.add(
        _make_candidate(
            "cell_00_worse",
            "a = 3\n",
            score=1.5,
            features={"complexity": 1.5, "speed": 0.15},
        )
    )
    prog_archive.add(
        _make_candidate(
            "cell_11",
            "a = 4\n",
            score=0.8,
            features={"complexity": 8.0, "speed": 0.9},
        )
    )

    grid = prog_archive.get_map_elites()
    assert set(grid.keys()) == {(0, 0), (1, 1)}
    assert grid[(0, 0)].program_id == "cell_00_high"
    assert grid[(1, 1)].program_id == "cell_11"


def test_pareto_front_tracking_and_domination():
    cfg = config.ArchiveConfig(num_islands=1, island_capacity=10)
    prog_archive = archive.ProgramArchive(cfg, seed=1)

    prog_archive.add(
        _make_candidate(
            "fast_low_acc",
            "v = 1\n",
            score=1.0,
            metrics={"accuracy": 0.6, "throughput": 100.0},
        )
    )
    prog_archive.add(
        _make_candidate(
            "slow_high_acc",
            "v = 2\n",
            score=2.0,
            metrics={"accuracy": 0.95, "throughput": 20.0},
        )
    )
    prog_archive.add(
        _make_candidate(
            "dominated",
            "v = 3\n",
            score=1.0,
            metrics={"accuracy": 0.5, "throughput": 10.0},
        )
    )
    front_ids = {cand.program_id for cand in prog_archive.get_pareto_front()}
    assert front_ids == {"fast_low_acc", "slow_high_acc"}

    prog_archive.add(
        _make_candidate(
            "dominates_all",
            "v = 4\n",
            score=3.0,
            metrics={"accuracy": 0.99, "throughput": 150.0},
        )
    )
    front_ids_after = {
        cand.program_id for cand in prog_archive.get_pareto_front()
    }
    assert front_ids_after == {"dominates_all"}


def test_ring_migration_copies_elites_clockwise():
    cfg = config.ArchiveConfig(
        num_islands=3,
        island_capacity=10,
        num_elites=2,
        migration_interval=3,
    )
    prog_archive = archive.ProgramArchive(cfg, seed=9)

    prog_archive.add(_make_candidate("i0_top", "c = 0\n", 10.0, island_id=0))
    prog_archive.add(_make_candidate("i1_top", "c = 1\n", 20.0, island_id=1))
    prog_archive.add(_make_candidate("i2_top", "c = 2\n", 30.0, island_id=2))

    assert "i0_top" in {
        c.program_id for c in prog_archive.get_island_candidates(1)
    }
    assert "i1_top" in {
        c.program_id for c in prog_archive.get_island_candidates(2)
    }
    assert "i2_top" in {
        c.program_id for c in prog_archive.get_island_candidates(0)
    }


def _strip_volatile_archive_fields(state: Mapping[str, Any]) -> dict[str, Any]:
    """Removes wall-clock timestamps and runtimes for exact state comparison."""
    cleaned = dict(state)
    normalized_programs: list[dict[str, Any]] = []
    for prog in state["programs"]:
        entry = dict(prog)
        entry["created_at"] = ""
        eval_entry = dict(entry["eval_result"])
        eval_entry["runtime_seconds"] = 0.0
        entry["eval_result"] = eval_entry
        normalized_programs.append(entry)
    cleaned["programs"] = normalized_programs
    return cleaned


def _normalize_traces(
    traces: list[models.TraceRecord],
) -> list[dict[str, Any]]:
    """Extracts deterministic trace fields ignoring wall-clock timings."""
    rows: list[dict[str, Any]] = []
    for record in traces:
        eval_part: dict[str, Any] | None = None
        if record.eval_result is not None:
            eval_part = {
                "passed": record.eval_result.passed,
                "score": record.eval_result.score,
                "metrics": dict(record.eval_result.metrics),
                "features": dict(record.eval_result.features),
                "diagnostics": record.eval_result.diagnostics,
                "error": record.eval_result.error,
            }
        rows.append(
            {
                "iteration": record.iteration,
                "status": record.status,
                "parent_id": record.parent_id,
                "candidate_id": record.candidate_id,
                "island_id": record.island_id,
                "engine_name": record.engine_name,
                "prompt": record.prompt,
                "raw_response": record.raw_response,
                "rationale": record.rationale,
                "diff_applied": record.diff_applied,
                "error": record.error,
                "eval_result": eval_part,
            }
        )
    return rows


def _create_deterministic_task(task_dir: pathlib.Path) -> config.TaskConfig:
    """Creates a tiny deterministic task with 6 scripted mock mutations."""
    seed_file = task_dir / "seed_program.py"
    seed_file.write_text(
        (
            "# EVOLVE-BLOCK-START\n"
            "def score_value() -> tuple[float, float]:\n"
            "    return 1.0, 0.2\n"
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
            "    val, feat = mod.score_value()\n"
            "    return {\n"
            '        "passed": True,\n'
            '        "score": float(val),\n'
            '        "metrics": {"val": float(val), "alt": 10.0 - val},\n'
            '        "features": {"feat": float(feat)},\n'
            '        "diagnostics": f"val={val:.2f}",\n'
            "    }\n"
        ),
        encoding="utf-8",
    )
    mock_responses = [
        (
            "Raise score to 2.0.\n```python\n"
            "def score_value() -> tuple[float, float]:\n"
            "    return 2.0, 0.4\n```"
        ),
        (
            "Try invalid syntax to exercise failure memory.\n```python\n"
            "def score_value(:\n"
            "    return 99.0, 0.5\n```"
        ),
        (
            "Raise score to 3.5.\n```python\n"
            "def score_value() -> tuple[float, float]:\n"
            "    return 3.5, 0.7\n```"
        ),
        (
            "Explore alternative cell.\n```python\n"
            "def score_value() -> tuple[float, float]:\n"
            "    return 2.8, 0.9\n```"
        ),
        (
            "Raise score to 5.0.\n```python\n"
            "def score_value() -> tuple[float, float]:\n"
            "    return 5.0, 0.6\n```"
        ),
        (
            "Raise score to 6.25.\n```python\n"
            "def score_value() -> tuple[float, float]:\n"
            "    return 6.25, 0.8\n```"
        ),
    ]
    return config.TaskConfig(
        name="resume_equiv_task",
        problem_description="Maximize score_value().",
        seed_program_path=str(seed_file),
        task_dir=str(task_dir),
        llm=config.LLMBackendConfig(
            backend="mock",
            mock_responses=mock_responses,
        ),
        archive=config.ArchiveConfig(
            num_islands=2,
            island_capacity=16,
            num_elites=2,
            num_inspirations=2,
            migration_interval=3,
            feature_bins={"feat": (0.0, 1.0, 4)},
        ),
        evaluator=config.EvaluatorConfig(
            evaluator_path=str(eval_file),
            mode="function",
            timeout_seconds=10.0,
        ),
        evolution=config.EvolutionConfig(
            max_iterations=6,
            max_workers=1,
            seed=123,
        ),
    )


def test_exact_resume_from_checkpoint_equivalence(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()

    straight_cfg = _create_deterministic_task(task_dir)
    straight_cfg.evolution.max_iterations = 6
    straight_dir = tmp_path / "run_straight"
    straight_ctrl = controller.EvolutionController(
        task_config=straight_cfg,
        run_dir=straight_dir,
    )
    straight_best = straight_ctrl.run()

    split_cfg = _create_deterministic_task(task_dir)
    split_cfg.evolution.max_iterations = 3
    split_dir = tmp_path / "run_split"
    part1_ctrl = controller.EvolutionController(
        task_config=split_cfg,
        run_dir=split_dir,
    )
    part1_ctrl.run()
    assert part1_ctrl.completed_iterations == 3

    part2_ctrl = controller.EvolutionController.resume(
        run_dir=split_dir,
        additional_iterations=3,
    )
    split_best = part2_ctrl.run()

    assert straight_best is not None
    assert split_best is not None
    assert straight_best.program_id == split_best.program_id
    assert straight_best.eval_result.score == 6.25
    assert split_best.eval_result.score == 6.25

    assert (straight_dir / "best_program.py").read_text(encoding="utf-8") == (
        split_dir / "best_program.py"
    ).read_text(encoding="utf-8")

    straight_store = storage.RunStorage(straight_dir)
    split_store = storage.RunStorage(split_dir)
    assert _normalize_traces(straight_store.read_traces()) == _normalize_traces(
        split_store.read_traces()
    )

    straight_ckpt = straight_store.load_checkpoint()
    split_ckpt = split_store.load_checkpoint()
    assert straight_ckpt is not None
    assert split_ckpt is not None
    assert straight_ckpt["next_iteration"] == split_ckpt["next_iteration"] == 7
    assert straight_ckpt["stats"] == split_ckpt["stats"]
    assert straight_ckpt["engine_state"] == split_ckpt["engine_state"]
    assert straight_ckpt["prompt_rng_state"] == split_ckpt["prompt_rng_state"]
    assert _strip_volatile_archive_fields(
        straight_ckpt["archive_state"]
    ) == _strip_volatile_archive_fields(split_ckpt["archive_state"])
