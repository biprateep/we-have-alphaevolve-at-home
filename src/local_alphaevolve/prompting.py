# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 local-alphaevolve contributors.
# Inspired by Google DeepMind's alphaevolve (Copyright 2026 Google LLC,
# Apache License 2.0).

"""Diagnostic mutation prompt builder with seeded stochastic strategies.

Constructs prompts that instruct CLI or HTTP LLMs to act strictly as pure
text/code mutators without calling tools or touching files on disk, while
surfacing parent diagnostics, diverse inspiration programs, and compact recent
failure summaries.
"""

from collections.abc import Mapping, Sequence
import math
import random
from typing import Any

from local_alphaevolve import exceptions
from local_alphaevolve import models
from local_alphaevolve import patching

_MAX_DIAGNOSTICS_PROMPT_CHARS = 2500
_MAX_RATIONALE_PROMPT_CHARS = 400
_MAX_RECENT_FAILURES = 2
_MAX_FAILURE_REASON_CHARS = 300

_TASK_INSTRUCTIONS: tuple[tuple[str, float], ...] = (
    (
        "Propose modifications to the current program that combine the "
        "strengths of the prior programs above to achieve higher scores.",
        0.20,
    ),
    (
        "Suggest a bold, unconventional algorithmic idea that nobody else "
        "would think of.",
        0.20,
    ),
    (
        "Suggest an algorithmic breakthrough or unconventional idea that "
        "substantially improves the current implementation.",
        0.15,
    ),
    (
        "Propose a clean, well-reasoned optimization inspired by domain "
        "and algorithmic expertise to push the primary metric higher.",
        0.20,
    ),
    (
        "Identify the main bottleneck or weakness revealed by the current "
        "program's metrics and diagnostics, and design a targeted fix.",
        0.15,
    ),
    (
        "Try a qualitatively different heuristic or representation from the "
        "current program while respecting every task constraint.",
        0.10,
    ),
)

_FOCUS_SENTENCES: tuple[tuple[str, float], ...] = (
    (
        "Focus on simplifying the code and eliminating wasted work instead of "
        "adding complexity.",
        0.25,
    ),
    (
        "Pay close attention to edge cases and numerical or boundary "
        "precision.",
        0.20,
    ),
    ("", 0.55),
)

_REASONING_DIRECTIVES: tuple[tuple[str, float], ...] = (
    (
        "Briefly state the limitation you are addressing and your rationale "
        "before giving the code edits.",
        0.50,
    ),
    ("Keep your explanation concise and direct.", 0.50),
)


def _encode_rng_state(rng_state: tuple[Any, ...]) -> list[Any]:
    """Converts ``random.Random.getstate()`` output to a JSON-safe list."""
    version = int(rng_state[0])
    internal = [int(word) for word in rng_state[1]]
    return [version, internal, rng_state[2]]


def _decode_rng_state(encoded: Sequence[Any]) -> tuple[Any, ...]:
    """Restores a ``random.Random.setstate()`` tuple from JSON-safe data."""
    if len(encoded) != 3:
        raise ValueError(
            f"Expected 3 elements in encoded RNG state, got {len(encoded)}"
        )
    version = int(encoded[0])
    internal = tuple(int(word) for word in encoded[1])
    return (version, internal, encoded[2])


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncates text cleanly to at most ``max_chars`` characters."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    keep = max(max_chars - 24, 0)
    return f"{stripped[:keep]}\n... [truncated]"


def _format_score(score: float) -> str:
    """Formats a scalar score safely including non-finite values."""
    if math.isfinite(score):
        return f"{score:.6g}"
    return str(score)


def _format_metrics(metrics: Mapping[str, float | bool]) -> str:
    """Formats evaluation metrics as a compact single-line summary."""
    if not metrics:
        return "{}"
    parts: list[str] = []
    for key in sorted(metrics):
        value = metrics[key]
        if isinstance(value, bool):
            parts.append(f"{key}={value}")
        else:
            parts.append(f"{key}={_format_score(float(value))}")
    return ", ".join(parts)


def _safe_mutable_code(code: str, evolve_entire_file: bool) -> str:
    """Extracts mutable code, falling back to full code on marker errors."""
    try:
        return patching.extract_mutable_code(
            code,
            evolve_entire_file=evolve_entire_file,
        )
    except exceptions.PatchError:
        return code


def _sample_weighted_choice(
    choices: Sequence[tuple[str, float]],
    rng: random.Random,
) -> str:
    """Samples one string from ``(value, weight)`` pairs using ``rng``."""
    total = sum(weight for _, weight in choices)
    threshold = rng.random() * total
    cumulative = 0.0
    for text, weight in choices:
        cumulative += weight
        if threshold <= cumulative:
            return text
    return choices[-1][0]


def _render_system_preamble() -> str:
    """Returns strict pure-text mutator rules forbidding tool or disk use."""
    return (
        "# System Instructions (Pure Text/Code Mutator)\n"
        "You are operating as a pure text and code mutator inside an "
        "automated evolutionary optimization loop.\n"
        "CRITICAL CONSTRAINTS:\n"
        "- DO NOT call any tools, functions, or MCP servers.\n"
        "- DO NOT run shell commands, inspect files, search directories, or "
        "edit any files on disk.\n"
        "- Output ONLY the requested text or JSON mutation response directly "
        "in your message."
    )


def _render_inspirations(
    parent_mutable: str,
    inspirations: Sequence[models.ProgramCandidate],
    evolve_entire_file: bool,
) -> str:
    """Renders deduplicated inspiration programs for prompt context."""
    seen_blocks = {parent_mutable.strip()}
    rendered: list[str] = []
    for candidate in inspirations:
        mutable_code = _safe_mutable_code(
            candidate.code,
            evolve_entire_file=evolve_entire_file,
        )
        key = mutable_code.strip()
        if key in seen_blocks:
            continue
        seen_blocks.add(key)
        index = len(rendered) + 1
        lines = [
            f"## Inspiration {index} (id={candidate.program_id})",
            f"- Score: {_format_score(candidate.eval_result.score)}",
            f"- Metrics: {_format_metrics(candidate.eval_result.metrics)}",
        ]
        if candidate.rationale.strip():
            rationale = _truncate_text(
                candidate.rationale,
                _MAX_RATIONALE_PROMPT_CHARS,
            )
            lines.append(f"- Rationale: {rationale}")
        lines.append("```python")
        lines.append(mutable_code.rstrip())
        lines.append("```")
        rendered.append("\n".join(lines))

    if not rendered:
        return ""
    body = "\n\n".join(rendered)
    return (
        "# Prior Inspiration Programs\n"
        "These previously discovered programs illustrate alternative "
        "approaches:\n\n"
        f"{body}"
    )


def _render_parent(
    parent: models.ProgramCandidate,
    parent_mutable: str,
    evolve_entire_file: bool,
) -> str:
    """Renders the parent program, metrics, diagnostics, and mutable code."""
    scope_note = (
        "The entire file below is mutable."
        if evolve_entire_file
        else (
            f"Only the code inside {patching.EVOLVE_START_MARKER} / "
            f"{patching.EVOLVE_END_MARKER} shown below is mutable."
        )
    )
    lines = [
        "# Current Program to Improve",
        scope_note,
        f"- Program ID: {parent.program_id}",
        f"- Score: {_format_score(parent.eval_result.score)}",
        f"- Passed: {parent.eval_result.passed}",
        f"- Metrics: {_format_metrics(parent.eval_result.metrics)}",
    ]
    if parent.eval_result.error:
        error_text = _truncate_text(
            parent.eval_result.error,
            _MAX_DIAGNOSTICS_PROMPT_CHARS,
        )
        lines.append(f"- Error: {error_text}")
    if parent.eval_result.diagnostics.strip():
        diagnostics = _truncate_text(
            parent.eval_result.diagnostics,
            _MAX_DIAGNOSTICS_PROMPT_CHARS,
        )
        lines.append(f"- Diagnostics:\n```\n{diagnostics}\n```")
    lines.append("```python")
    lines.append(parent_mutable.rstrip())
    lines.append("```")
    return "\n".join(lines)


def _render_recent_failures(
    recent_failures: Sequence[models.TraceRecord] | None,
) -> str:
    """Formats a compact summary of recent failed mutation attempts."""
    if not recent_failures:
        return ""
    selected = list(recent_failures[-_MAX_RECENT_FAILURES:])
    items: list[str] = []
    for record in selected:
        reason = record.error or ""
        if (
            not reason
            and record.eval_result is not None
            and record.eval_result.error
        ):
            reason = record.eval_result.error
        if (
            not reason
            and record.eval_result is not None
            and record.eval_result.diagnostics
        ):
            reason = record.eval_result.diagnostics
        reason_text = _truncate_text(
            reason or "evaluation failed",
            _MAX_FAILURE_REASON_CHARS,
        )
        summary = f"- Iteration {record.iteration} ({record.status}): "
        if record.rationale.strip():
            rationale = _truncate_text(record.rationale, 160)
            summary = f"{summary}idea='{rationale}' -> {reason_text}"
        else:
            summary = f"{summary}{reason_text}"
        items.append(summary)
    joined = "\n".join(items)
    return f"# Recent Failed Attempts (Avoid Repeating)\n{joined}"


def _render_search_replace_example() -> str:
    """Returns a compact 2-block SEARCH/REPLACE few-shot example."""
    search = patching.SEARCH_MARKER
    divider = patching.DIVIDER_MARKER
    replace = patching.REPLACE_MARKER
    return (
        "Example (2 coordinated small blocks):\n"
        "```python\n"
        f"{search}\n"
        "    step_size = 0.1\n"
        f"{divider}\n"
        "    step_size = 0.05\n"
        "    decay = 0.99\n"
        f"{replace}\n"
        "```\n"
        "and\n"
        "```python\n"
        f"{search}\n"
        "    return score\n"
        f"{divider}\n"
        "    step_size *= decay\n"
        "    return score\n"
        f"{replace}\n"
        "```"
    )


def _render_json_output_format() -> str:
    """Returns strict JSON output formatting rules."""
    search = patching.SEARCH_MARKER
    divider = patching.DIVIDER_MARKER
    replace = patching.REPLACE_MARKER
    return (
        "# Output Format (Strict JSON)\n"
        "Return ONLY a single valid JSON object with no surrounding "
        "markdown fences:\n"
        '{"rationale": "<short explanation of the improvement>", '
        '"diff": "<one or more SEARCH/REPLACE blocks>", '
        '"replacement_block": null}\n'
        "Inside `diff`, use exact SEARCH/REPLACE blocks:\n"
        f"{search}\n"
        "<exact existing lines from the mutable code>\n"
        f"{divider}\n"
        "<replacement lines>\n"
        f"{replace}\n"
        "Every SEARCH section must match the current mutable code "
        "character-for-character. Break large edits into a series of "
        "small, consistent blocks. Alternatively, if rewriting the entire "
        'mutable block is cleaner, set `"diff": ""` and place the full '
        "mutable replacement code in `replacement_block`."
    )


def _render_output_format(use_json_schema: bool) -> str:
    """Returns output formatting rules for JSON-schema or SEARCH/REPLACE."""
    if use_json_schema:
        return _render_json_output_format()
    search = patching.SEARCH_MARKER
    divider = patching.DIVIDER_MARKER
    replace = patching.REPLACE_MARKER
    example = _render_search_replace_example()
    return (
        "# SEARCH/REPLACE Block Rules\n"
        "Describe every code change using fenced SEARCH/REPLACE blocks:\n"
        "```python\n"
        f"{search}\n"
        "<exact contiguous lines from the current mutable code>\n"
        f"{divider}\n"
        "<replacement lines>\n"
        f"{replace}\n"
        "```\n"
        "Rules:\n"
        "- Every SEARCH section must match the current mutable code "
        "character-for-character, including indentation.\n"
        "- Break large edits into a series of small, concise blocks that each "
        "change a small portion of the mutable code.\n"
        "- Include just enough surrounding lines to match uniquely and ensure "
        "all edits are mutually consistent.\n"
        "- Do not modify code outside the mutable block.\n"
        "- Ensure the resulting Python code is syntactically valid.\n\n"
        f"{example}\n\n"
        "ONLY EVER RETURN CODE IN A SEARCH/REPLACE BLOCK!"
    )


def _sample_mutation_directive(rng: random.Random) -> str:
    """Samples the stochastic mutation task section using ``rng``."""
    task_instruction = _sample_weighted_choice(_TASK_INSTRUCTIONS, rng)
    focus_sentence = _sample_weighted_choice(_FOCUS_SENTENCES, rng)
    reasoning_directive = _sample_weighted_choice(_REASONING_DIRECTIVES, rng)
    parts = [task_instruction]
    if focus_sentence:
        parts.append(focus_sentence)
    parts.append(reasoning_directive)
    return f"# Mutation Task\n{' '.join(parts)}"


class PromptSampler:
    """Builds diagnostic evolutionary prompts with seeded stochastic strategies.

    Attributes:
        evolve_entire_file: Whether the full source file is treated as mutable
            instead of only `# EVOLVE-BLOCK-START`/`# EVOLVE-BLOCK-END` blocks.
    """

    def __init__(
        self,
        seed: int = 42,
        evolve_entire_file: bool = False,
    ) -> None:
        """Initializes a deterministic prompt sampler.

        Args:
            seed: Seed for the internal ``random.Random`` instance.
            evolve_entire_file: When True, includes the full program text as
                mutable code rather than extracting evolve blocks.
        """
        self._seed = seed
        self._rng = random.Random(seed)
        self.evolve_entire_file = evolve_entire_file

    def build_prompt(
        self,
        problem_description: str,
        parent: models.ProgramCandidate,
        inspirations: Sequence[models.ProgramCandidate],
        use_json_schema: bool = False,
        recent_failures: Sequence[models.TraceRecord] | None = None,
    ) -> str:
        """Builds a mutation prompt for the LLM backend.

        Args:
            problem_description: Natural-language description of the task,
                constraints, and optimization objective.
            parent: Parent program candidate selected for mutation.
            inspirations: Diverse archive programs providing alternative ideas.
            use_json_schema: When True, instructs the model to emit a strict
                JSON payload instead of fenced SEARCH/REPLACE blocks.
            recent_failures: Optional recent failed trace records to help the
                model avoid repeating broken ideas.

        Returns:
            Formatted prompt string ready to send to an LLM engine.
        """
        parent_mutable = _safe_mutable_code(
            parent.code,
            evolve_entire_file=self.evolve_entire_file,
        )
        sections: list[str] = [
            _render_system_preamble(),
            f"# Problem Description\n{problem_description.strip()}",
        ]
        inspirations_section = _render_inspirations(
            parent_mutable=parent_mutable,
            inspirations=inspirations,
            evolve_entire_file=self.evolve_entire_file,
        )
        if inspirations_section:
            sections.append(inspirations_section)

        sections.append(
            _render_parent(
                parent=parent,
                parent_mutable=parent_mutable,
                evolve_entire_file=self.evolve_entire_file,
            )
        )
        failures_section = _render_recent_failures(recent_failures)
        if failures_section:
            sections.append(failures_section)

        sections.append(_render_output_format(use_json_schema=use_json_schema))
        sections.append(_sample_mutation_directive(self._rng))
        return "\n\n".join(sections)

    def get_rng_state(self) -> list[Any]:
        """Returns the JSON-safe RNG state for exact checkpoint resumption."""
        return _encode_rng_state(self._rng.getstate())

    def set_rng_state(self, rng_state: Sequence[Any]) -> None:
        """Restores the internal RNG state from serialized checkpoint data.

        Args:
            rng_state: JSON-safe state previously returned by
                ``get_rng_state()``.
        """
        self._rng.setstate(_decode_rng_state(rng_state))

    def to_state(self) -> dict[str, Any]:
        """Serializes sampler settings and RNG state to a JSON-safe dict."""
        return {
            "seed": self._seed,
            "evolve_entire_file": self.evolve_entire_file,
            "rng_state": self.get_rng_state(),
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restores sampler RNG state in place from a checkpoint mapping.

        Args:
            state: Dictionary previously produced by ``to_state()``.
        """
        if "rng_state" in state and state["rng_state"] is not None:
            self.set_rng_state(state["rng_state"])

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "PromptSampler":
        """Reconstructs a ``PromptSampler`` from serialized checkpoint state.

        Args:
            state: Dictionary previously produced by ``to_state()``.

        Returns:
            Restored sampler whose subsequent prompts match bit-for-bit.
        """
        sampler = cls(
            seed=int(state.get("seed", 42)),
            evolve_entire_file=bool(state.get("evolve_entire_file", False)),
        )
        sampler.load_state(state)
        return sampler
