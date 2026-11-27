# Copyright 2026 local-alphaevolve contributors.
# SPDX-License-Identifier: Apache-2.0
"""Tests for evolve-block parsing, diff patching, and syntax validation."""

import json

import pytest

from local_alphaevolve import exceptions
from local_alphaevolve import models
from local_alphaevolve import patching

_SINGLE_BLOCK_PROGRAM = (
    "HEADER = 1\n"
    "\n"
    "# EVOLVE-BLOCK-START\n"
    "def compute(value: int) -> int:\n"
    "    return value + 1\n"
    "# EVOLVE-BLOCK-END\n"
    "\n"
    "FOOTER = 2\n"
)

_MULTI_BLOCK_PROGRAM = (
    "CONST = 10\n"
    "# EVOLVE-BLOCK-START\n"
    "def part_one(x: int) -> int:\n"
    "    return x + 1\n"
    "# EVOLVE-BLOCK-END\n"
    "MID = 20\n"
    "# EVOLVE-BLOCK-START\n"
    "def part_two(x: int) -> int:\n"
    "    return x * 2\n"
    "# EVOLVE-BLOCK-END\n"
)


def test_parse_single_evolve_block_roundtrip():
    blocks = patching.parse_evolve_blocks(_SINGLE_BLOCK_PROGRAM)
    assert "".join(block.code for block in blocks) == _SINGLE_BLOCK_PROGRAM
    mutable = [block for block in blocks if block.is_mutable]
    immutable = [block for block in blocks if not block.is_mutable]
    assert len(mutable) == 1
    assert len(immutable) == 2
    assert "def compute" in mutable[0].code
    assert "HEADER = 1" in immutable[0].code
    assert "FOOTER = 2" in immutable[1].code
    assert patching.extract_mutable_code(_SINGLE_BLOCK_PROGRAM) == (
        mutable[0].code
    )


def test_parse_multiple_evolve_blocks():
    blocks = patching.parse_evolve_blocks(_MULTI_BLOCK_PROGRAM)
    assert "".join(block.code for block in blocks) == _MULTI_BLOCK_PROGRAM
    mutable = [block for block in blocks if block.is_mutable]
    assert len(mutable) == 2
    assert "part_one" in mutable[0].code
    assert "part_two" in mutable[1].code
    extracted = patching.extract_mutable_code(_MULTI_BLOCK_PROGRAM)
    assert "part_one" in extracted
    assert "part_two" in extracted
    assert "MID = 20" not in extracted


def test_parse_evolve_entire_file_without_markers():
    plain_code = "def solve() -> int:\n    return 42\n"
    blocks = patching.parse_evolve_blocks(plain_code, evolve_entire_file=True)
    assert len(blocks) == 1
    assert blocks[0].is_mutable is True
    assert blocks[0].code == plain_code
    assert (
        patching.extract_mutable_code(plain_code, evolve_entire_file=True)
        == plain_code
    )


@pytest.mark.parametrize(
    "bad_code",
    [
        "def no_markers() -> int:\n    return 1\n",
        "# EVOLVE-BLOCK-START\ndef unclosed() -> int:\n    return 1\n",
        "# EVOLVE-BLOCK-END\ndef stray_end() -> int:\n    return 1\n",
        (
            "# EVOLVE-BLOCK-START\n"
            "# EVOLVE-BLOCK-START\n"
            "x = 1\n"
            "# EVOLVE-BLOCK-END\n"
        ),
        "# EVOLVE-BLOCK-START # EVOLVE-BLOCK-END\nx = 1\n",
    ],
)
def test_parse_malformed_evolve_markers_raises(bad_code):
    with pytest.raises(exceptions.PatchError):
        patching.parse_evolve_blocks(bad_code)


def test_apply_search_replace_inside_mutable_block():
    diff_text = (
        "<<<<<<< SEARCH\n"
        "    return value + 1\n"
        "=======\n"
        "    return value + 2\n"
        ">>>>>>> REPLACE"
    )
    payload = models.MutationPayload(
        raw_text=diff_text,
        rationale="Increment step size.",
        diff_text=diff_text,
    )
    mutated, summary = patching.apply_mutation(_SINGLE_BLOCK_PROGRAM, payload)
    assert "return value + 2" in mutated
    assert "HEADER = 1" in mutated
    assert "FOOTER = 2" in mutated
    assert "-    return value + 1" in summary
    assert "+    return value + 2" in summary


def test_apply_multiple_search_replace_across_multiple_blocks():
    diff_text = (
        "<<<<<<< SEARCH\n"
        "    return x + 1\n"
        "=======\n"
        "    return x + 5\n"
        ">>>>>>> REPLACE\n\n"
        "<<<<<<< SEARCH\n"
        "    return x * 2\n"
        "=======\n"
        "    return x * 3\n"
        ">>>>>>> REPLACE"
    )
    payload = models.MutationPayload(raw_text=diff_text, diff_text=diff_text)
    mutated, _ = patching.apply_mutation(_MULTI_BLOCK_PROGRAM, payload)
    assert "return x + 5" in mutated
    assert "return x * 3" in mutated
    assert "CONST = 10" in mutated
    assert "MID = 20" in mutated


def test_apply_search_replace_rejects_immutable_region():
    diff_text = (
        "<<<<<<< SEARCH\nHEADER = 1\n=======\nHEADER = 999\n>>>>>>> REPLACE"
    )
    payload = models.MutationPayload(raw_text=diff_text, diff_text=diff_text)
    with pytest.raises(exceptions.PatchError, match="mutable"):
        patching.apply_mutation(_SINGLE_BLOCK_PROGRAM, payload)


def test_apply_search_replace_rejects_missing_match_and_noop():
    missing_diff = (
        "<<<<<<< SEARCH\n"
        "    return nonexistent\n"
        "=======\n"
        "    return 0\n"
        ">>>>>>> REPLACE"
    )
    with pytest.raises(exceptions.PatchError):
        patching.apply_mutation(
            _SINGLE_BLOCK_PROGRAM,
            models.MutationPayload(raw_text=missing_diff),
        )

    noop_diff = (
        "<<<<<<< SEARCH\n"
        "    return value + 1\n"
        "=======\n"
        "    return value + 1\n"
        ">>>>>>> REPLACE"
    )
    with pytest.raises(exceptions.PatchError, match="identical"):
        patching.apply_mutation(
            _SINGLE_BLOCK_PROGRAM,
            models.MutationPayload(raw_text=noop_diff),
        )


def test_full_evolve_block_replacement_strips_duplicate_markers():
    replacement = (
        "# EVOLVE-BLOCK-START\n"
        "def compute(value: int) -> int:\n"
        "    return value * 10\n"
        "# EVOLVE-BLOCK-END\n"
    )
    payload = models.MutationPayload(
        raw_text=replacement,
        replacement_block=replacement,
    )
    mutated, _ = patching.apply_mutation(_SINGLE_BLOCK_PROGRAM, payload)
    assert "return value * 10" in mutated
    assert mutated.count(patching.EVOLVE_START_MARKER) == 1
    assert mutated.count(patching.EVOLVE_END_MARKER) == 1


def test_full_replacement_rejected_for_multiple_mutable_blocks():
    payload = models.MutationPayload(
        raw_text="def f() -> int:\n    return 0\n",
        replacement_block="def f() -> int:\n    return 0\n",
    )
    with pytest.raises(exceptions.PatchError, match="exactly 1 mutable block"):
        patching.apply_mutation(_MULTI_BLOCK_PROGRAM, payload)


def test_parse_mutation_text_json_structured_output():
    structured_diff = json.dumps(
        {
            "rationale": "Use multiplication.",
            "diff": (
                "<<<<<<< SEARCH\n"
                "    return value + 1\n"
                "=======\n"
                "    return value * 2\n"
                ">>>>>>> REPLACE"
            ),
            "replacement_block": None,
        }
    )
    rationale, diff_text, replacement = patching.parse_mutation_text(
        structured_diff
    )
    assert rationale == "Use multiplication."
    assert patching.SEARCH_MARKER in diff_text
    assert replacement is None

    code_json = json.dumps(
        {
            "rationale": "Rewrite function.",
            "diff": "",
            "code": "def compute(value: int) -> int:\n    return 99\n",
        }
    )
    structured_code = f"Here is the JSON:\n```json\n{code_json}\n```"
    rationale2, diff2, replacement2 = patching.parse_mutation_text(
        structured_code
    )
    assert rationale2 == "Rewrite function."
    assert not diff2
    assert replacement2 is not None
    assert "return 99" in replacement2


def test_parse_mutation_text_malformed_json_fallbacks():
    malformed_with_escaped_diff = (
        '{"rationale": "broken json, "diff": '
        '"<<<<<<< SEARCH\\n    return value + 1\\n=======\\n'
        '    return value + 7\\n>>>>>>> REPLACE"'
    )
    _, diff_text, replacement = patching.parse_mutation_text(
        malformed_with_escaped_diff
    )
    assert replacement is None
    assert "return value + 7" in diff_text
    mutated, _ = patching.apply_mutation(
        _SINGLE_BLOCK_PROGRAM,
        models.MutationPayload(raw_text=malformed_with_escaped_diff),
    )
    assert "return value + 7" in mutated

    malformed_with_fenced_python = (
        '{"rationale": "unterminated\n'
        "Use a direct replacement instead:\n"
        "```python\n"
        "def compute(value: int) -> int:\n"
        "    return value + 42\n"
        "```\n"
    )
    _, diff2, replacement2 = patching.parse_mutation_text(
        malformed_with_fenced_python
    )
    assert not diff2
    assert replacement2 is not None
    mutated2, _ = patching.apply_mutation(
        _SINGLE_BLOCK_PROGRAM,
        models.MutationPayload(raw_text=malformed_with_fenced_python),
    )
    assert "return value + 42" in mutated2


def test_syntax_validation_rejects_invalid_python():
    with pytest.raises(exceptions.SyntaxValidationError):
        patching.validate_python_syntax("def broken(:\n    pass\n")

    broken_diff = (
        "<<<<<<< SEARCH\n"
        "    return value + 1\n"
        "=======\n"
        "    return (value + 1\n"
        ">>>>>>> REPLACE"
    )
    with pytest.raises(exceptions.SyntaxValidationError):
        patching.apply_mutation(
            _SINGLE_BLOCK_PROGRAM,
            models.MutationPayload(raw_text=broken_diff, diff_text=broken_diff),
        )
