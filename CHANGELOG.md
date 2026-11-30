# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-11-29

### Added

- **Live model & reasoning-effort discovery**
  (`local_alphaevolve.llm.discovery`, `algo-evolve models`, MCP `list_models`):
  - Discovers available models, supported reasoning effort levels, and
    vendor/user defaults across `agy` (`agy models` with effort-variant family
    grouping), `codex` (`${CODEX_HOME:-~/.codex}/models_cache.json` +
    `config.toml`, with official public fallback), `claude`
    (`${CLAUDE_CONFIG_DIR:-~/.claude}/settings.json` + official stable aliases),
    and OpenAI-compatible HTTP servers (`GET /models`).
  - Added `algo-evolve models [--backend agy|claude|codex|openai] [--api-base URL] [--json]`.
- **Reusable user-owned backend & ensemble profiles**
  (`local_alphaevolve.profiles`, `~/.config/algo-evolve/profiles.yaml`,
  overridable via `ALGO_EVOLVE_PROFILES_PATH`):
  - Added `algo-evolve profiles [list | show <name> | delete <name>]` and
    `algo-evolve run --profile <name>` (applied before explicit CLI overrides).
  - Added MCP `manage_profiles` tool and `profile` / `save_as_profile` support
    on `configure_task`.
- **Dynamic 3-round interactive pre-launch handover:** Upgraded
  `get_launch_questionnaire` and `skills/algo-evolve/SKILL.md` to 3 rounds
  (Round 1 `backend_profile` -> Round 2 live `list_models` `model_effort` picker
  -> Round 3 AlphaEvolve/ERA `budget_search`), plus effort-scaled LLM timeouts
  (`120s`–`300s` via `recommended_timeout_for_effort`).
- **Per-arm latency & reward-per-minute telemetry:**
  - Persisted `TraceRecord.latency_seconds` on mutation traces and added
    `controller.summarize_engine_performance(traces)` computing per-engine
    `calls`, `evaluated`, `accepted`, `errors`, `avg_latency_seconds`,
    `total_latency_seconds`, `best_score`, `mean_reward`, and
    `reward_per_minute`.
  - Surfaced `engine_performance` in `EvolutionController.get_summary()`,
    `algo-evolve inspect <run_dir>`, and MCP `inspect_run`.

### Changed

- Expanded reasoning effort levels across CLI, config, and MCP to
  `default | none | minimal | low | medium | high | xhigh | max | ultra`
  (`default` clears effort override to use the vendor default).
- Enabled native `xhigh` effort on `ClaudeCLIEngine`, native `max` and `ultra`
  reasoning effort on `CodexCLIEngine`, and automatic omission of conflicting
  `--effort` flags on `AgyCLIEngine` when an effort-variant `model_id` is
  specified.

## [0.2.0] - 2026-11-28

### Added

- **Unified AlphaEvolve + Google Research ERA architecture** (inspired by
  Aygün et al., 2025, `arXiv:2509.06503`; Brenner et al., 2026,
  `arXiv:2605.16191`):
  - Scale-invariant rank-normalized Flat UCB / PUCT parent selection
    (`compute_rank_scores`, `compute_puct_scores`,
    `archive.selection_strategy: softmax | puct | hybrid`, `archive.puct_c`,
    `archive.puct_backprop_on_failure`).
  - Ancestor visit backpropagation (`ProgramCandidate.num_visits`,
    `ProgramArchive.backpropagate_visit`, `get_ancestor_ids`, `get_children`,
    `record_failed_expansion`) and parallel virtual loss
    (`apply_virtual_loss` / `revert_virtual_loss`) for `max_workers > 1`.
  - Cross-branch recombination sampling prioritizing high-rank and Pareto-front
    non-ancestor/non-descendant inspirations.
  - Per-parent sibling-outcome memory (`# Prior Attempts From This Exact Parent`,
    capped to the last 3 outcomes per parent) and `research_ideas` hypothesis
    seeding, both persisted in `checkpoint.json` for bit-exact resume.
  - Structured ERA `<explanation>` / `<plan>` / `<rewrite>` prompt and parser
    support (`evolution.prompt_style: alphaevolve | era_plan_rewrite | hybrid`),
    with `hybrid` escalating to `era_plan_rewrite` on stagnation or
    `frontier_cadence` iterations.
  - Outer Agent #1 Anti-Reward-Hacking Audit Loop in
    `skills/algo-evolve/SKILL.md`.
- **CLI flags:** Added `--selection-strategy`, `--puct-c`, and `--prompt-style`
  to `algo-evolve run` (and `local-alphaevolve run`).
- **`algo-evolve` branding & aliases:** Added `algo-evolve` and
  `algo-evolve-mcp` console scripts alongside backward-compatible
  `local-alphaevolve` and `local-alphaevolve-mcp` aliases; renamed MCP server
  and agent skill to `algo-evolve` (`skills/algo-evolve/SKILL.md`).
- **One-command installer & release automation:** Added `scripts/install.sh`,
  `scripts/install_config.py`, `scripts/release.sh`, `INSTALL.md`,
  `.github/workflows/ci.yml`, and `.github/workflows/release.yml` with
  ownership-checked idempotent skill symlinking (including corrected Codex skill
  path `~/.agents/skills/algo-evolve`), locked atomic MCP registration,
  `--dry-run`, and `--uninstall`.
- **MCP ERA handover presets:** Added `Hybrid Islands + ERA PUCT` and
  `ERA Tree Search (PUCT + Recombination)` options to
  `get_launch_questionnaire` and optional `research_ideas`,
  `selection_strategy`, and `prompt_style` parameters to `scaffold_task`,
  `configure_task`, and `run_evolution`.

### Changed

- Updated `skills/algo-evolve/SKILL.md` and `README.md` for `v0.2.0`,
  documenting the unified AlphaEvolve + ERA workflow, corrected Codex skill path
  (`~/.agents/skills/algo-evolve`), and noting that coding-agent CLIs (`agy`,
  `claude`, `codex`) remain strictly user-installed prerequisites.

## [0.1.0] - 2026-11-26

### Added

- Initial release of `local-alphaevolve` ("We Have AlphaEvolve At Home"), a
  CLI-first local evolutionary coding harness inspired by Google DeepMind's
  AlphaEvolve (`arXiv:2506.13131`).
- Island populations with ring migration, MAP-Elites feature grids, global and
  per-metric elites, Pareto-front tracking, and deterministic JSON-serializable
  RNG state for bit-exact checkpoint/resume.
- Pure-API isolated CLI mutators (`agy`, `claude`, `codex`), local
  OpenAI-compatible HTTP backend (`vLLM`, `Ollama`), mock engine, and
  multi-backend ensembles (`weighted`, `ucb1`, `discounted_ucb`, `tiered`).
- GPU-ready isolated subprocess evaluator supporting custom `python_bin`,
  process-group timeouts, per-worker `CUDA_VISIBLE_DEVICES`, and DeepMind
  `scores_to_maximize` dicts.
- Flexible stopping budgets (`--iterations`, `--unlimited`, `--max-time`,
  `--target-score`, `--max-stagnant`, graceful `SIGINT`/`SIGTERM` checkpoints).
- Dual-mode MCP server (`local-alphaevolve-mcp`) with 10 tools including
  two-round interactive pre-launch handover (`get_launch_questionnaire` /
  `configure_task`), plus 9-task benchmark suite under `benchmarks/` and
  examples under `examples/`.
