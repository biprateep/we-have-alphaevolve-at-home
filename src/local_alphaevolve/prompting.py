# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 local-alphaevolve contributors.
# Inspired by Google DeepMind's alphaevolve (Copyright 2026 Google LLC,
# Apache License 2.0).
# Adapted in part from Google Research's ERA (Copyright 2026 Google LLC,
# Apache License 2.0).

"""Diagnostic mutation prompt builder with AlphaEvolve and ERA strategies.

Constructs prompts that instruct CLI or HTTP LLMs to act strictly as pure
text/code mutators without calling tools or touching files on disk, while
surfacing parent diagnostics, diverse cross-branch inspiration programs,
sibling outcome memory, domain research hypotheses, and either surgical
SEARCH/REPLACE or ERA ``<explanation>``/``<plan>``/``<rewrite>`` output rules.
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
_MAX_SIBLING_OUTCOMES = 3
_MAX_FAILURE_REASON_CHARS = 300
_VALID_PROMPT_STYLES = frozenset({"alphaevolve", "era_plan_rewrite", "hybrid"})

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


def _format_inspiration_entry(
    index: int,
    candidate: models.ProgramCandidate,
    mutable_code: str,
) -> str:
    """Formats a single inspiration candidate section."""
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
    return "\n".join(lines)


def _render_inspirations(
    parent: models.ProgramCandidate,
    parent_mutable: str,
    inspirations: Sequence[models.ProgramCandidate],
    evolve_entire_file: bool,
) -> tuple[str, bool]:
    """Renders deduplicated inspirations and flags non-ancestor branches."""
    seen_blocks = {parent_mutable.strip()}
    rendered: list[str] = []
    has_cross_branch = False
    for candidate in inspirations:
        mutable_code = _safe_mutable_code(
            candidate.code,
            evolve_entire_file=evolve_entire_file,
        )
        key = mutable_code.strip()
        if key in seen_blocks:
            continue
        seen_blocks.add(key)
        if candidate.program_id not in {parent.program_id, parent.parent_id}:
            has_cross_branch = True
        rendered.append(
            _format_inspiration_entry(
                len(rendered) + 1,
                candidate,
                mutable_code,
            )
        )

    if not rendered:
        return ("", False)
    body = "\n\n".join(rendered)
    section = (
        "# Prior Inspiration Programs\n"
        "These previously discovered programs illustrate alternative "
        "approaches:\n\n"
        f"{body}"
    )
    return (section, has_cross_branch)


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


def _extract_failure_reason(record: models.TraceRecord) -> str:
    """Extracts a concise diagnostic reason from a failed trace record."""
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
    return _truncate_text(
        reason or "evaluation failed",
        _MAX_FAILURE_REASON_CHARS,
    )


def _render_recent_failures(
    recent_failures: Sequence[models.TraceRecord] | None,
) -> str:
    """Formats a compact summary of recent failed mutation attempts."""
    if not recent_failures:
        return ""
    selected = list(recent_failures[-_MAX_RECENT_FAILURES:])
    items: list[str] = []
    for record in selected:
        reason_text = _extract_failure_reason(record)
        summary = f"- Iteration {record.iteration} ({record.status}): "
        if record.rationale.strip():
            rationale = _truncate_text(record.rationale, 160)
            summary = f"{summary}idea='{rationale}' -> {reason_text}"
        else:
            summary = f"{summary}{reason_text}"
        items.append(summary)
    joined = "\n".join(items)
    return f"# Recent Failed Attempts (Avoid Repeating)\n{joined}"


def _render_sibling_outcomes(
    sibling_outcomes: Sequence[models.TraceRecord] | None,
) -> str:
    """Formats prior attempts branched directly from the current parent."""
    if not sibling_outcomes:
        return ""
    selected = list(sibling_outcomes[-_MAX_SIBLING_OUTCOMES:])
    items: list[str] = []
    for record in selected:
        if (
            record.eval_result is not None
            and record.eval_result.passed
            and math.isfinite(record.eval_result.score)
        ):
            outcome = f"score={_format_score(record.eval_result.score)}"
        else:
            outcome = f"error={_extract_failure_reason(record)}"
        idea = (
            _truncate_text(record.rationale, 160)
            if record.rationale.strip()
            else "(no rationale)"
        )
        items.append(
            f"- Iter {record.iteration} ({record.status}): {idea} -> {outcome}"
        )
    joined = "\n".join(items)
    return (
        "# Prior Attempts From This Exact Parent\n"
        "Do NOT repeat these already-tried modifications; try a genuinely "
        "different improvement:\n"
        f"{joined}"
    )


def _render_research_idea(research_idea: str | None) -> str:
    """Formats an optional domain hypothesis to explore on this iteration."""
    if research_idea is None or not research_idea.strip():
        return ""
    return (
        "# Research Hypothesis to Explore\n"
        "Incorporate and test the following domain hypothesis concretely in "
        "your mutation:\n"
        f"{research_idea.strip()}"
    )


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


def _render_era_plan_rewrite_format(evolve_entire_file: bool) -> str:
    """Returns ERA 3-part ``<explanation>``/``<plan>``/``<rewrite>`` rules."""
    scope_rule = (
        "Provide the complete replacement Python file inside `<rewrite>`."
        if evolve_entire_file
        else (
            "Provide ONLY the complete replacement code for the mutable block "
            f"between {patching.EVOLVE_START_MARKER} and "
            f"{patching.EVOLVE_END_MARKER} inside `<rewrite>` (do not repeat "
            "the marker lines or immutable outer code)."
        )
    )
    return (
        "# Output Format (ERA Structured Explanation, Plan, and Rewrite)\n"
        "Respond using these exact three XML-style sections:\n"
        "<explanation>\n"
        "Diagnose the current program's main bottleneck, failure modes, or "
        "missed algorithmic opportunities.\n"
        "</explanation>\n"
        "<plan>\n"
        "1. Concrete step-by-step algorithmic plan for the improved design.\n"
        "2. How each change addresses the diagnostics and constraints.\n"
        "</plan>\n"
        "<rewrite>\n"
        "```python\n"
        "<complete, syntactically valid replacement mutable code>\n"
        "```\n"
        "</rewrite>\n"
        f"Rules:\n- {scope_rule}\n"
        "- Make sure the rewritten code is self-contained, preserves required "
        "function signatures, and passes Python syntax validation."
    )


def _render_output_format(
    use_json_schema: bool,
    prompt_style: str,
    evolve_entire_file: bool,
) -> str:
    """Returns output formatting rules for JSON, ERA rewrite, or diff mode."""
    if use_json_schema:
        return _render_json_output_format()
    if prompt_style == "era_plan_rewrite":
        return _render_era_plan_rewrite_format(evolve_entire_file)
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


def _sample_mutation_directive(
    rng: random.Random,
    has_cross_branch: bool,
) -> str:
    """Samples the stochastic mutation task section using ``rng``."""
    task_instruction = _sample_weighted_choice(_TASK_INSTRUCTIONS, rng)
    focus_sentence = _sample_weighted_choice(_FOCUS_SENTENCES, rng)
    reasoning_directive = _sample_weighted_choice(_REASONING_DIRECTIVES, rng)
    parts = [task_instruction]
    if has_cross_branch:
        parts.append(
            "Cross-Branch Recombination: synthesize the strongest "
            "complementary mechanisms from the non-ancestor inspiration "
            "programs with the current program to leap past local optima."
        )
    if focus_sentence:
        parts.append(focus_sentence)
    parts.append(reasoning_directive)
    return f"# Mutation Task\n{' '.join(parts)}"


class PromptSampler:
    """Builds diagnostic evolutionary prompts with AlphaEvolve and ERA modes.

    Attributes:
        evolve_entire_file: Whether the full source file is treated as mutable
            instead of only `# EVOLVE-BLOCK-START`/`# EVOLVE-BLOCK-END` blocks.
        prompt_style: Default prompt formatting style (``"alphaevolve"``,
            ``"era_plan_rewrite"``, or ``"hybrid"``).
    """

    def __init__(
        self,
        seed: int = 42,
        evolve_entire_file: bool = False,
        prompt_style: str = "alphaevolve",
    ) -> None:
        """Initializes a deterministic prompt sampler.

        Args:
            seed: Seed for the internal ``random.Random`` instance.
            evolve_entire_file: When True, includes the full program text as
                mutable code rather than extracting evolve blocks.
            prompt_style: Default prompt output protocol (``"alphaevolve"``,
                ``"era_plan_rewrite"``, or ``"hybrid"``).
        """
        if prompt_style not in _VALID_PROMPT_STYLES:
            raise ValueError(
                f"prompt_style must be one of {sorted(_VALID_PROMPT_STYLES)}: "
                f"{prompt_style=}"
            )
        self._seed = seed
        self._rng = random.Random(seed)
        self.evolve_entire_file = evolve_entire_file
        self.prompt_style = prompt_style

    def build_prompt(
        self,
        problem_description: str,
        parent: models.ProgramCandidate,
        inspirations: Sequence[models.ProgramCandidate],
        use_json_schema: bool = False,
        recent_failures: Sequence[models.TraceRecord] | None = None,
        sibling_outcomes: Sequence[models.TraceRecord] | None = None,
        research_idea: str | None = None,
        prompt_style_override: str | None = None,
    ) -> str:
        """Builds a mutation prompt for the LLM backend.

        Args:
            problem_description: Natural-language description of the task,
                constraints, and optimization objective.
            parent: Parent program candidate selected for mutation.
            inspirations: Diverse archive programs providing alternative ideas.
            use_json_schema: When True, instructs the model to emit a strict
                JSON payload instead of fenced blocks or XML tags.
            recent_failures: Optional recent failed trace records to help the
                model avoid repeating broken ideas.
            sibling_outcomes: Optional prior trace records branched directly
                from ``parent`` to prevent duplicate sibling attempts.
            research_idea: Optional domain hypothesis to explore concretely on
                this iteration.
            prompt_style_override: Optional per-iteration prompt style
                override (``"alphaevolve"`` or ``"era_plan_rewrite"``).

        Returns:
            Formatted prompt string ready to send to an LLM engine.
        """
        effective_style = (
            prompt_style_override
            if prompt_style_override is not None
            else self.prompt_style
        )
        parent_mutable = _safe_mutable_code(
            parent.code,
            evolve_entire_file=self.evolve_entire_file,
        )
        inspirations_section, has_cross_branch = _render_inspirations(
            parent=parent,
            parent_mutable=parent_mutable,
            inspirations=inspirations,
            evolve_entire_file=self.evolve_entire_file,
        )
        sections = [
            _render_system_preamble(),
            f"# Problem Description\n{problem_description.strip()}",
            inspirations_section,
            _render_parent(
                parent=parent,
                parent_mutable=parent_mutable,
                evolve_entire_file=self.evolve_entire_file,
            ),
            _render_sibling_outcomes(sibling_outcomes),
            _render_recent_failures(recent_failures),
            _render_research_idea(research_idea),
            _render_output_format(
                use_json_schema=use_json_schema,
                prompt_style=effective_style,
                evolve_entire_file=self.evolve_entire_file,
            ),
            _sample_mutation_directive(
                self._rng,
                has_cross_branch=has_cross_branch,
            ),
        ]
        return "\n\n".join(section for section in sections if section)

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
            "prompt_style": self.prompt_style,
            "rng_state": self.get_rng_state(),
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Restores sampler settings and RNG state in place from a checkpoint.

        Args:
            state: Dictionary previously produced by ``to_state()``.
        """
        if "prompt_style" in state and isinstance(state["prompt_style"], str):
            self.prompt_style = state["prompt_style"]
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
            prompt_style=str(state.get("prompt_style", "alphaevolve")),
        )
        sampler.load_state(state)
        return sampler
