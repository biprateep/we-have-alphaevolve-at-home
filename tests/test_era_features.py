# Copyright 2026 local-alphaevolve contributors.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Google Research ERA PUCT, XML tags, sibling memory, and ideas."""

from collections.abc import Mapping
import math
import pathlib
from typing import Any

import pytest

from local_alphaevolve import archive
from local_alphaevolve import cli
from local_alphaevolve import config
from local_alphaevolve import controller
from local_alphaevolve import models
from local_alphaevolve import patching
from local_alphaevolve import prompting
from local_alphaevolve import storage
from local_alphaevolve.llm import mock_engine

_SEED_PROGRAM = (
    "CONST = 1\n"
    "# EVOLVE-BLOCK-START\n"
    "def score_value() -> float:\n"
    "    return 1.0\n"
    "# EVOLVE-BLOCK-END\n"
)


def _cand(
    program_id: str,
    code: str,
    score: float,
    parent_id: str | None = None,
    num_visits: int = 0,
    island_id: int = 0,
) -> models.ProgramCandidate:
    """Constructs a passing ProgramCandidate for ERA archive tests."""
    return models.ProgramCandidate(
        program_id=program_id,
        code=code,
        eval_result=models.EvalResult(
            passed=True,
            score=score,
            metrics={"val": score},
        ),
        parent_id=parent_id,
        island_id=island_id,
        num_visits=num_visits,
    )


def _write_score_task(
    task_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Creates a minimal deterministic task for ERA controller runs."""
    task_dir.mkdir(parents=True, exist_ok=True)
    seed_file = task_dir / "seed_program.py"
    seed_file.write_text(_SEED_PROGRAM, encoding="utf-8")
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


def _era_response(value: float, note: str = "Improve score") -> str:
    """Builds an ERA XML rewrite response setting ``score_value()``."""
    return (
        f"<explanation>{note}</explanation>\n"
        f"<plan>1. Return {value}.</plan>\n"
        "<rewrite>\n"
        "```python\n"
        "def score_value() -> float:\n"
        f"    return {value}\n"
        "```\n"
        "</rewrite>"
    )


def _strip_volatile_archive(state: Mapping[str, Any]) -> dict[str, Any]:
    """Removes wall-clock timestamps and runtimes for exact state comparison."""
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


def test_rank_scores_scale_invariance_and_puct_formula():
    single = [_cand("only", "x = 1\n", 42.0)]
    assert archive.compute_rank_scores(single) == {"only": 0.5}

    normal = [
        _cand("a", "a = 1\n", 1.0, num_visits=2),
        _cand("b", "b = 1\n", 2.0, num_visits=0),
        _cand("c", "c = 1\n", 3.0, num_visits=4),
    ]
    outlier = [
        _cand("a", "a = 1\n", -1e6, num_visits=2),
        _cand("b", "b = 1\n", 2.0, num_visits=0),
        _cand("c", "c = 1\n", 1e9, num_visits=4),
    ]
    assert archive.compute_rank_scores(normal) == {"a": 0.0, "b": 0.5, "c": 1.0}
    assert archive.compute_rank_scores(outlier) == (
        archive.compute_rank_scores(normal)
    )

    puct = archive.compute_puct_scores(normal, puct_c=1.5)
    sqrt_total = math.sqrt(6.0)
    assert math.isclose(puct["a"], 0.0 + 1.5 * (1 / 3) * sqrt_total / 3.0)
    assert math.isclose(puct["b"], 0.5 + 1.5 * (1 / 3) * sqrt_total / 1.0)
    assert math.isclose(puct["c"], 1.0 + 1.5 * (1 / 3) * sqrt_total / 5.0)
    assert puct["b"] > puct["c"]


def test_ancestor_backprop_failure_backprop_and_virtual_loss():
    cfg = config.ArchiveConfig(
        num_islands=1,
        selection_strategy="puct",
        puct_c=1.0,
        puct_backprop_on_failure=True,
    )
    prog_archive = archive.ProgramArchive(cfg, seed=5)
    root = _cand("root", "x = 0\n", 1.0, parent_id=None)
    child = _cand("child", "x = 1\n", 2.0, parent_id="root")
    grand = _cand("grand", "x = 2\n", 3.0, parent_id="child")

    prog_archive.add(root)
    assert root.num_visits == 0
    prog_archive.add(child)
    assert root.num_visits == 1
    assert child.num_visits == 1
    prog_archive.add(grand)
    assert root.num_visits == 2
    assert child.num_visits == 2
    assert grand.num_visits == 1
    assert prog_archive.get_ancestor_ids("grand") == {"root", "child"}
    assert [c.program_id for c in prog_archive.get_children("root")] == [
        "child"
    ]

    size_before = prog_archive.size
    prog_archive.record_failed_expansion("grand")
    assert prog_archive.size == size_before
    assert grand.num_visits == 2
    assert child.num_visits == 3
    assert root.num_visits == 3

    prog_archive.apply_virtual_loss("grand")
    assert grand.num_visits == 3
    assert root.num_visits == 4
    prog_archive.revert_virtual_loss("grand")
    assert grand.num_visits == 2
    assert root.num_visits == 3

    no_fail_cfg = config.ArchiveConfig(
        num_islands=1,
        selection_strategy="puct",
        puct_backprop_on_failure=False,
    )
    no_fail_archive = archive.ProgramArchive(no_fail_cfg, seed=5)
    node = _cand("n0", "n = 0\n", 1.0)
    no_fail_archive.add(node)
    no_fail_archive.record_failed_expansion("n0")
    assert node.num_visits == 0


def test_puct_cross_branch_inspirations_and_hybrid_selection():
    cfg = config.ArchiveConfig(
        num_islands=2,
        num_inspirations=1,
        selection_strategy="puct",
        puct_c=1.0,
    )
    prog_archive = archive.ProgramArchive(cfg, seed=9)
    prog_archive.add(_cand("seed", "x = 0\n", 1.0, parent_id=None))
    prog_archive.add(_cand("branch_a", "x = 1\n", 5.0, parent_id="seed"))
    prog_archive.add(_cand("branch_b", "x = 2\n", 4.0, parent_id="seed"))
    prog_archive.add(_cand("leaf_a", "x = 3\n", 9.0, parent_id="branch_a"))

    parent, inspirations, _ = prog_archive.sample_parent_and_inspirations()
    assert parent.program_id == "leaf_a"
    assert len(inspirations) == 1
    assert inspirations[0].program_id == "branch_b"

    hybrid_cfg = config.ArchiveConfig(
        num_islands=2,
        num_inspirations=1,
        softmax_temperature=1.0,
        selection_strategy="hybrid",
        puct_c=1.0,
    )
    hybrid_archive = archive.ProgramArchive(hybrid_cfg, seed=11)
    hybrid_archive.add(_cand("seed", "x = 0\n", 1.0, parent_id=None))
    hybrid_archive.add(_cand("branch_a", "x = 1\n", 5.0, parent_id="seed"))
    hybrid_archive.add(_cand("branch_b", "x = 2\n", 4.0, parent_id="seed"))
    hybrid_archive.add(_cand("leaf_a", "x = 3\n", 9.0, parent_id="branch_a"))
    picked = {
        hybrid_archive.sample_parent_and_inspirations()[0].program_id
        for _ in range(20)
    }
    assert "leaf_a" in picked
    assert len(picked) >= 2


def test_patching_era_xml_full_rewrite_and_nested_diff():
    era_rewrite = _era_response(7.5, note="Bottleneck is constant return.")
    rationale, diff_text, replacement = patching.parse_mutation_text(
        era_rewrite
    )
    assert "Bottleneck is constant return." in rationale
    assert "Plan: 1. Return 7.5." in rationale
    assert not diff_text
    assert replacement is not None
    mutated, _ = patching.apply_mutation(
        _SEED_PROGRAM,
        models.MutationPayload(raw_text=era_rewrite),
    )
    assert "return 7.5" in mutated
    assert "CONST = 1" in mutated

    era_nested_diff = (
        "<explanation>Small constant tweak</explanation>\n"
        "<plan>Bump return value via SEARCH/REPLACE.</plan>\n"
        "<rewrite>\n"
        "<<<<<<< SEARCH\n"
        "    return 1.0\n"
        "=======\n"
        "    return 4.25\n"
        ">>>>>>> REPLACE\n"
        "</rewrite>"
    )
    rat2, diff2, rep2 = patching.parse_mutation_text(era_nested_diff)
    assert "Small constant tweak" in rat2
    assert patching.SEARCH_MARKER in diff2
    assert rep2 is None
    mutated2, _ = patching.apply_mutation(
        _SEED_PROGRAM,
        models.MutationPayload(raw_text=era_nested_diff),
    )
    assert "return 4.25" in mutated2


def test_prompt_sampler_sibling_outcomes_ideas_and_era_format():
    parent = _cand("leaf_a", _SEED_PROGRAM, 2.0, parent_id="branch_a")
    other_branch = _cand(
        "branch_b",
        _SEED_PROGRAM.replace("1.0", "3.0"),
        3.0,
        parent_id="seed",
    )
    siblings = [
        models.TraceRecord(
            iteration=idx,
            status="eval_failed" if idx == 2 else "accepted",
            parent_id="leaf_a",
            candidate_id=None if idx == 2 else f"c_{idx}",
            island_id=0,
            engine_name="mock",
            prompt="",
            raw_response="",
            rationale=f"Try heuristic {idx}",
            diff_applied="",
            eval_result=models.EvalResult(
                passed=idx != 2,
                score=float("-inf") if idx == 2 else 1.5 + idx,
                error="overflow" if idx == 2 else None,
            ),
            error="overflow" if idx == 2 else None,
            timestamp="2026-01-01T00:00:00Z",
        )
        for idx in range(1, 5)
    ]
    sampler = prompting.PromptSampler(seed=3, prompt_style="era_plan_rewrite")
    prompt = sampler.build_prompt(
        problem_description="Maximize score_value().",
        parent=parent,
        inspirations=[other_branch],
        sibling_outcomes=siblings,
        research_idea="Try adaptive Nelder-Mead restarts.",
    )
    assert "# Prior Attempts From This Exact Parent" in prompt
    assert "Try heuristic 1" not in prompt
    assert "Try heuristic 4" in prompt
    assert "# Research Hypothesis to Explore" in prompt
    assert "adaptive Nelder-Mead restarts" in prompt
    assert "<explanation>" in prompt
    assert "<plan>" in prompt
    assert "<rewrite>" in prompt
    assert "Cross-Branch Recombination" in prompt


def test_controller_research_ideas_and_hybrid_prompt_switching(tmp_path):
    seed_file, eval_file = _write_score_task(tmp_path / "task")
    responses = [
        _era_response(0.8, note="stagnant 1"),
        _era_response(0.7, note="stagnant 2"),
        _era_response(4.0, note="breakthrough"),
        _era_response(4.5, note="cadence polish"),
    ]
    engine = mock_engine.MockLLMEngine(responses=responses, name="spy_mock")
    cfg = config.TaskConfig(
        name="era_hybrid_task",
        problem_description="Maximize score_value().",
        seed_program_path=str(seed_file),
        task_dir=str(tmp_path / "task"),
        research_ideas=["Idea Alpha", "Idea Beta"],
        archive=config.ArchiveConfig(
            num_islands=1,
            selection_strategy="puct",
            puct_c=1.0,
        ),
        evaluator=config.EvaluatorConfig(
            evaluator_path=str(eval_file),
            mode="function",
        ),
        evolution=config.EvolutionConfig(
            max_iterations=4,
            seed=17,
            prompt_style="hybrid",
            stagnation_escalation_steps=1,
            frontier_cadence=4,
        ),
    )
    run_dir = tmp_path / "run"
    ctrl = controller.EvolutionController(cfg, run_dir, engine=engine)
    best = ctrl.run()
    assert best is not None
    assert best.eval_result.score == 4.5

    prompts = engine.recorded_prompts
    assert len(prompts) == 4
    assert "Idea Alpha" in prompts[0]
    assert "ONLY EVER RETURN CODE IN A SEARCH/REPLACE BLOCK!" in prompts[0]
    assert "Idea Beta" in prompts[1]
    assert "<explanation>" in prompts[1]
    assert "# Prior Attempts From This Exact Parent" in prompts[1]
    assert "<explanation>" in prompts[3]

    ckpt = storage.RunStorage(run_dir).load_checkpoint()
    assert ckpt is not None
    assert ckpt["tried_ideas_count"] == 2
    assert ckpt["parent_outcomes"]


@pytest.mark.parametrize("selection_strategy", ("puct", "hybrid"))
def test_exact_resume_equivalence_puct_and_hybrid(
    selection_strategy,
    tmp_path,
):
    task_dir = tmp_path / f"task_{selection_strategy}"
    seed_file, eval_file = _write_score_task(task_dir)
    responses = [
        _era_response(2.0, "step 1"),
        "<explanation>broken</explanation><rewrite>def bad(:\n</rewrite>",
        _era_response(3.5, "step 3"),
        _era_response(2.5, "step 4"),
        _era_response(5.0, "step 5"),
        _era_response(6.25, "step 6"),
    ]

    def _cfg(max_iters: int) -> config.TaskConfig:
        return config.TaskConfig(
            name=f"resume_{selection_strategy}",
            problem_description="Maximize score_value().",
            seed_program_path=str(seed_file),
            task_dir=str(task_dir),
            research_ideas=["First hypothesis", "Second hypothesis"],
            llm=config.LLMBackendConfig(
                backend="mock",
                mock_responses=responses,
            ),
            archive=config.ArchiveConfig(
                num_islands=2,
                selection_strategy=selection_strategy,
                puct_c=1.0,
            ),
            evaluator=config.EvaluatorConfig(
                evaluator_path=str(eval_file),
                mode="function",
            ),
            evolution=config.EvolutionConfig(
                max_iterations=max_iters,
                seed=29,
                prompt_style="hybrid",
                stagnation_escalation_steps=2,
                frontier_cadence=3,
            ),
        )

    straight_dir = tmp_path / f"straight_{selection_strategy}"
    controller.EvolutionController(_cfg(6), straight_dir).run()

    split_dir = tmp_path / f"split_{selection_strategy}"
    controller.EvolutionController(_cfg(3), split_dir).run()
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
        (r.iteration, r.status, r.parent_id, r.candidate_id, r.prompt)
        for r in straight_store.read_traces()
    ]
    split_rows = [
        (r.iteration, r.status, r.parent_id, r.candidate_id, r.prompt)
        for r in split_store.read_traces()
    ]
    assert straight_rows == split_rows

    straight_ckpt = straight_store.load_checkpoint()
    split_ckpt = split_store.load_checkpoint()
    assert straight_ckpt is not None
    assert split_ckpt is not None
    assert straight_ckpt["tried_ideas_count"] == split_ckpt["tried_ideas_count"]
    assert _strip_volatile_archive(
        straight_ckpt["archive_state"]
    ) == _strip_volatile_archive(split_ckpt["archive_state"])


def test_cli_era_flags_apply_to_run(tmp_path):
    bench_dir = (
        pathlib.Path(__file__).resolve().parent.parent
        / "examples"
        / "bin_packing"
    )
    run_dir = tmp_path / "cli_era_run"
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
            "--selection-strategy",
            "puct",
            "--puct-c",
            "0.75",
            "--prompt-style",
            "hybrid",
            "--seed",
            "42",
        ]
    )
    assert exit_code == 0
    saved_cfg = storage.RunStorage(run_dir).load_task_config()
    assert saved_cfg.archive.selection_strategy == "puct"
    assert saved_cfg.archive.puct_c == 0.75
    assert saved_cfg.evolution.prompt_style == "hybrid"
