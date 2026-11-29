# Copyright 2026 local-alphaevolve contributors
# Adapted in part from Google DeepMind's AlphaEvolve
# (Copyright 2026 Google LLC).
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

"""Evolve-block parsing, diff patching, and syntax validation utilities."""

from __future__ import annotations

import ast
import dataclasses
import difflib
import json
import re
from typing import Any

from local_alphaevolve import exceptions
from local_alphaevolve import models

SEARCH_MARKER = "<<<<<<< SEARCH"
DIVIDER_MARKER = "======="
REPLACE_MARKER = ">>>>>>> REPLACE"
EVOLVE_START_MARKER = "# EVOLVE-BLOCK-START"
EVOLVE_END_MARKER = "# EVOLVE-BLOCK-END"

_PYTHON_FENCE_RE = re.compile(
    r"```(?:python|py)[ \t]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_GENERIC_FENCE_RE = re.compile(
    r"```[ \t]*\r?\n(.*?)```",
    re.DOTALL,
)
_JSON_FENCE_RE = re.compile(
    r"```json[ \t]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_ERA_EXPLANATION_RE = re.compile(
    r"<explanation>(.*?)</explanation>",
    re.DOTALL | re.IGNORECASE,
)
_ERA_PLAN_RE = re.compile(
    r"<plan>(.*?)</plan>",
    re.DOTALL | re.IGNORECASE,
)
_ERA_REWRITE_RE = re.compile(
    r"<rewrite>(.*?)</rewrite>",
    re.DOTALL | re.IGNORECASE,
)


@dataclasses.dataclass
class EvolveBlock:
    """A contiguous region of source code marked as mutable or immutable.

    Attributes:
      code: Exact source text contained in this block.
      is_mutable: Whether this block may be modified by LLM mutations.
    """

    code: str
    is_mutable: bool


def _strip_single_trailing_newline(text: str) -> str:
    """Removes at most one trailing newline (CRLF or LF) from text."""
    if text.endswith("\r\n"):
        return text[:-2]
    if text.endswith("\n"):
        return text[:-1]
    return text


def parse_evolve_blocks(
    code: str,
    evolve_entire_file: bool = False,
) -> list[EvolveBlock]:
    """Splits Python source code into mutable and immutable evolve blocks.

    Regions enclosed between ``# EVOLVE-BLOCK-START`` and
    ``# EVOLVE-BLOCK-END`` lines become mutable blocks; all surrounding code,
    including the marker lines themselves, remains immutable.

    Args:
      code: Full Python source file text.
      evolve_entire_file: If True, treats the entire source text as a single
        mutable block without requiring markers.

    Returns:
      Ordered list of :class:`EvolveBlock` segments whose concatenation
      reconstructs ``code``.

    Raises:
      PatchError: If ``evolve_entire_file`` is False and markers are missing,
        nested, mismatched, or unclosed.
    """
    if evolve_entire_file:
        return [EvolveBlock(code=code, is_mutable=True)]
    if EVOLVE_START_MARKER not in code and EVOLVE_END_MARKER not in code:
        raise exceptions.PatchError(
            "No evolve block markers found in program. Add "
            f"{EVOLVE_START_MARKER!r} and {EVOLVE_END_MARKER!r} or enable "
            "evolve_entire_file."
        )
    return _scan_evolve_block_lines(code)


def _scan_evolve_block_lines(code: str) -> list[EvolveBlock]:
    """Scans source lines to segment evolve blocks and validate markers."""
    blocks: list[EvolveBlock] = []
    current_lines: list[str] = []
    in_mutable = False

    for line_idx, line in enumerate(code.splitlines(keepends=True), start=1):
        has_start = EVOLVE_START_MARKER in line
        has_end = EVOLVE_END_MARKER in line
        if has_start and has_end:
            raise exceptions.PatchError(
                f"Both evolve markers appear on line {line_idx}."
            )
        if has_start:
            if in_mutable:
                raise exceptions.PatchError(
                    f"Nested {EVOLVE_START_MARKER} on line {line_idx}."
                )
            current_lines.append(line)
            blocks.append(EvolveBlock("".join(current_lines), is_mutable=False))
            current_lines = []
            in_mutable = True
        elif has_end:
            if not in_mutable:
                raise exceptions.PatchError(
                    f"Unexpected {EVOLVE_END_MARKER} on line {line_idx}."
                )
            blocks.append(EvolveBlock("".join(current_lines), is_mutable=True))
            current_lines = [line]
            in_mutable = False
        else:
            current_lines.append(line)

    if in_mutable:
        raise exceptions.PatchError(
            f"Unclosed {EVOLVE_START_MARKER}: reached end of file."
        )
    if current_lines:
        blocks.append(EvolveBlock("".join(current_lines), is_mutable=False))
    return blocks


def extract_mutable_code(
    code: str,
    evolve_entire_file: bool = False,
) -> str:
    """Extracts the mutable code region(s) from a program.

    Args:
      code: Full Python source file text.
      evolve_entire_file: Whether the full file is treated as mutable.

    Returns:
      The mutable block text (or newline-joined mutable blocks if multiple
      mutable regions exist).

    Raises:
      PatchError: If evolve block markers are missing or malformed.
    """
    blocks = parse_evolve_blocks(code, evolve_entire_file=evolve_entire_file)
    mutable = [block.code for block in blocks if block.is_mutable]
    if len(mutable) == 1:
        return mutable[0]
    return "\n".join(mutable)


def extract_edit_blocks(text: str) -> list[tuple[str, str]]:
    """Extracts ``SEARCH/REPLACE`` edit pairs from fenced or raw LLM text.

    Args:
      text: Raw or fenced text potentially containing ``SEARCH/REPLACE``
        blocks.

    Returns:
      Ordered list of ``(search_text, replace_text)`` tuples.
    """
    edits: list[tuple[str, str]] = []
    state = "outside"
    search_lines: list[str] = []
    replace_lines: list[str] = []

    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if state == "outside":
            if stripped == SEARCH_MARKER:
                state = "search"
                search_lines = []
        elif state == "search":
            if stripped == DIVIDER_MARKER:
                state = "replace"
                replace_lines = []
            elif stripped == SEARCH_MARKER:
                search_lines = []
            else:
                search_lines.append(line)
        elif state == "replace":
            if stripped == REPLACE_MARKER:
                search_text = _strip_single_trailing_newline(
                    "".join(search_lines)
                )
                replace_text = _strip_single_trailing_newline(
                    "".join(replace_lines)
                )
                edits.append((search_text, replace_text))
                state = "outside"
                search_lines = []
                replace_lines = []
            else:
                replace_lines.append(line)

    return edits


def extract_code_block(text: str) -> str | None:
    """Extracts a fenced Python code block when no diff markers are present.

    Args:
      text: Raw LLM response text.

    Returns:
      Extracted Python source code without outer fences, or None if no
      suitable fenced block is found.
    """
    for pattern in (_PYTHON_FENCE_RE, _GENERIC_FENCE_RE):
        for match in pattern.finditer(text):
            body = match.group(1)
            if SEARCH_MARKER in body and REPLACE_MARKER in body:
                continue
            cleaned = _strip_single_trailing_newline(body)
            if cleaned.strip():
                return cleaned
    return None


def _try_parse_json_object(raw_text: str) -> dict[str, Any] | None:
    """Attempts to extract a JSON object from raw text, fences, or prose."""
    candidates: list[str] = [raw_text.strip()]
    for match in _JSON_FENCE_RE.finditer(raw_text):
        candidates.append(match.group(1).strip())
    if _ERA_REWRITE_RE.search(raw_text) is None:
        first_brace = raw_text.find("{")
        last_brace = raw_text.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidates.append(raw_text[first_brace : last_brace + 1])

    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _format_edits_as_diff_text(edits: list[tuple[str, str]]) -> str:
    """Formats parsed edit pairs back into canonical SEARCH/REPLACE blocks."""
    parts: list[str] = []
    for search_text, replace_text in edits:
        parts.append(
            f"{SEARCH_MARKER}\n{search_text}\n"
            f"{DIVIDER_MARKER}\n{replace_text}\n"
            f"{REPLACE_MARKER}"
        )
    return "\n\n".join(parts)


def _extract_rationale_before(raw_text: str, marker: str) -> str:
    """Extracts leading rationale prose occurring before ``marker``."""
    index = raw_text.find(marker)
    if index <= 0:
        return ""
    prefix = raw_text[:index].strip()
    prefix = re.sub(r"```[a-zA-Z0-9_-]*\s*$", "", prefix).strip()
    return prefix


def _parse_from_json_dict(
    parsed: dict[str, Any],
) -> tuple[str, str, str | None] | None:
    """Extracts ``(rationale, diff_text, replacement_block)`` from JSON."""
    relevant_keys = {"rationale", "diff", "replacement_block", "code"}
    if not (relevant_keys & set(parsed)):
        return None
    rationale = str(parsed.get("rationale") or "").strip()
    diff_raw = parsed.get("diff")
    diff_text = diff_raw if isinstance(diff_raw, str) else ""
    rep_raw = parsed.get("replacement_block")
    if rep_raw is None:
        rep_raw = parsed.get("code")
    replacement_block = (
        rep_raw if isinstance(rep_raw, str) and rep_raw.strip() else None
    )
    if (
        not diff_text.strip()
        and replacement_block is not None
        and extract_edit_blocks(replacement_block)
    ):
        diff_text = replacement_block
        replacement_block = None
    if not diff_text.strip() and replacement_block is None:
        return None
    return rationale, diff_text, replacement_block


def _recover_escaped_edits(raw_text: str) -> list[tuple[str, str]]:
    """Recovers SEARCH/REPLACE blocks from malformed JSON or inline markers."""
    if SEARCH_MARKER not in raw_text or REPLACE_MARKER not in raw_text:
        return []
    text = raw_text
    if "\\n" in text:
        text = (
            text.replace("\\r\\n", "\n")
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace('\\"', '"')
        )
    normalized = re.sub(
        rf"[^\n]*{re.escape(SEARCH_MARKER)}[ \t]*\r?\n?",
        f"\n{SEARCH_MARKER}\n",
        text,
    )
    normalized = re.sub(
        rf"{re.escape(REPLACE_MARKER)}[^\n]*",
        f"{REPLACE_MARKER}\n",
        normalized,
    )
    return extract_edit_blocks(normalized)


def _parse_era_xml_tags(
    raw_text: str,
) -> tuple[str, str, str | None] | None:
    """Parses ERA ``<explanation>``/``<plan>``/``<rewrite>`` tagged output."""
    rewrite_match = _ERA_REWRITE_RE.search(raw_text)
    if rewrite_match is None:
        return None
    explanation_match = _ERA_EXPLANATION_RE.search(raw_text)
    plan_match = _ERA_PLAN_RE.search(raw_text)
    rationale_parts: list[str] = []
    if explanation_match is not None and explanation_match.group(1).strip():
        rationale_parts.append(explanation_match.group(1).strip())
    if plan_match is not None and plan_match.group(1).strip():
        rationale_parts.append(f"Plan: {plan_match.group(1).strip()}")
    rationale = "\n\n".join(rationale_parts)
    if not rationale:
        rationale = raw_text[: rewrite_match.start()].strip()

    rewrite_body = rewrite_match.group(1)
    edits = extract_edit_blocks(rewrite_body)
    if not edits:
        edits = _recover_escaped_edits(rewrite_body)
    if edits:
        return rationale, _format_edits_as_diff_text(edits), None

    fenced = extract_code_block(rewrite_body)
    if fenced is not None:
        return rationale, "", fenced

    cleaned = rewrite_body.strip("\r\n")
    if cleaned.strip():
        return rationale, "", cleaned
    return None


def parse_mutation_text(raw_text: str) -> tuple[str, str, str | None]:
    """Parses raw LLM output into rationale, diff text, and replacement code.

    Supports structured JSON objects (with ``rationale``, ``diff``,
    ``replacement_block``, or ``code``), ERA ``<explanation>``/``<plan>``/
    ``<rewrite>`` XML tags, raw or fenced ``SEARCH/REPLACE`` blocks, and fenced
    Python replacement blocks, recovering gracefully from surrounding prose or
    malformed JSON.

    Args:
      raw_text: Unprocessed text returned by an LLM backend.

    Returns:
      A tuple ``(rationale, diff_text, replacement_block)``.
    """
    parsed_json = _try_parse_json_object(raw_text)
    if parsed_json is not None:
        from_json = _parse_from_json_dict(parsed_json)
        if from_json is not None:
            return from_json

    from_era = _parse_era_xml_tags(raw_text)
    if from_era is not None:
        return from_era

    edits = extract_edit_blocks(raw_text)
    if not edits:
        edits = _recover_escaped_edits(raw_text)
    if edits:
        rationale = ""
        if parsed_json is not None and isinstance(
            parsed_json.get("rationale"), str
        ):
            rationale = parsed_json["rationale"].strip()
        else:
            rationale = _extract_rationale_before(raw_text, SEARCH_MARKER)
        return rationale, _format_edits_as_diff_text(edits), None

    code_block = extract_code_block(raw_text)
    if code_block is not None:
        rationale = ""
        if parsed_json is not None and isinstance(
            parsed_json.get("rationale"), str
        ):
            rationale = parsed_json["rationale"].strip()
        else:
            rationale = _extract_rationale_before(raw_text, "```")
        return rationale, "", code_block

    return raw_text.strip(), "", None


def validate_python_syntax(code: str, filename: str = "<candidate>") -> None:
    """Validates that ``code`` is syntactically valid Python via ``ast.parse``.

    Args:
      code: Python source code to check.
      filename: Logical filename reported in syntax diagnostics.

    Raises:
      SyntaxValidationError: If ``code`` contains a Python syntax error.
    """
    try:
        ast.parse(code, filename=filename)
    except SyntaxError as error:
        raise exceptions.SyntaxValidationError(
            f"Syntax error in {filename} at line {error.lineno}: {error.msg}"
        ) from error


def _strip_evolve_markers(replacement: str) -> str:
    """Removes duplicate evolve block marker lines from replacement code."""
    kept_lines = [
        line
        for line in replacement.splitlines(keepends=True)
        if EVOLVE_START_MARKER not in line and EVOLVE_END_MARKER not in line
    ]
    return "".join(kept_lines)


def _apply_edit_to_mutable_blocks(
    blocks: list[EvolveBlock],
    search_text: str,
    replace_text: str,
) -> bool:
    """Applies one SEARCH/REPLACE edit to the first matching mutable block."""
    if not search_text:
        return False
    for block in blocks:
        if not block.is_mutable:
            continue
        if not replace_text and f"{search_text}\n" in block.code:
            block.code = block.code.replace(f"{search_text}\n", "", 1)
            return True
        if search_text in block.code:
            block.code = block.code.replace(search_text, replace_text, 1)
            return True
    return False


def _apply_edits_strictly(
    blocks: list[EvolveBlock],
    edits: list[tuple[str, str]],
) -> None:
    """Applies all SEARCH/REPLACE edits strictly within mutable blocks."""
    for edit_idx, (search_text, replace_text) in enumerate(edits, start=1):
        matched = _apply_edit_to_mutable_blocks(
            blocks, search_text, replace_text
        )
        if not matched:
            raise exceptions.PatchError(
                f"SEARCH block #{edit_idx} did not match any mutable region."
            )


def _apply_replacement_block(
    blocks: list[EvolveBlock],
    replacement_block: str,
    evolve_entire_file: bool,
) -> None:
    """Replaces the single mutable block with cleaned replacement code."""
    mutable_blocks = [block for block in blocks if block.is_mutable]
    if len(mutable_blocks) != 1:
        raise exceptions.PatchError(
            "Full replacement requires exactly 1 mutable block, "
            f"found {len(mutable_blocks)}."
        )
    cleaned = _strip_evolve_markers(replacement_block)
    if not evolve_entire_file and cleaned and not cleaned.endswith("\n"):
        cleaned = f"{cleaned}\n"
    mutable_blocks[0].code = cleaned


def apply_mutation(
    original_code: str,
    payload: models.MutationPayload,
    evolve_entire_file: bool = False,
) -> tuple[str, str]:
    """Applies a mutation payload strictly inside mutable evolve blocks.

    Supports both ``SEARCH/REPLACE`` diffs and single-block full replacement,
    then verifies Python syntax with :func:`validate_python_syntax`.

    Args:
      original_code: Parent program source code.
      payload: Structured mutation payload from an LLM engine.
      evolve_entire_file: Whether the entire file is mutable.

    Returns:
      A tuple ``(mutated_code, applied_diff_summary)`` where
      ``applied_diff_summary`` is a unified diff string.

    Raises:
      PatchError: If no edit matches mutable code, markers are invalid, or the
        resulting code is identical to ``original_code``.
      SyntaxValidationError: If the mutated program fails ``ast.parse``.
    """
    blocks = parse_evolve_blocks(
        original_code, evolve_entire_file=evolve_entire_file
    )
    diff_text = payload.diff_text
    replacement_block = payload.replacement_block
    if not diff_text and replacement_block is None and payload.raw_text:
        _, diff_text, replacement_block = parse_mutation_text(payload.raw_text)

    edits = extract_edit_blocks(diff_text) if diff_text else []
    if edits:
        _apply_edits_strictly(blocks, edits)
    elif replacement_block is not None:
        _apply_replacement_block(blocks, replacement_block, evolve_entire_file)
    else:
        raise exceptions.PatchError(
            "Mutation payload contains no valid SEARCH/REPLACE diff or "
            "replacement block."
        )

    mutated_code = "".join(block.code for block in blocks)
    if mutated_code == original_code:
        raise exceptions.PatchError(
            "Mutation produced code identical to the original program."
        )

    validate_python_syntax(mutated_code)
    diff_summary = "".join(
        difflib.unified_diff(
            original_code.splitlines(keepends=True),
            mutated_code.splitlines(keepends=True),
            fromfile="parent.py",
            tofile="candidate.py",
        )
    )
    return mutated_code, diff_summary
