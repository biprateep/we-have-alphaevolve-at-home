---
name: algo-evolve
description: >-
  Run local, CLI-first evolutionary coding loops unifying AlphaEvolve and
  Google Research ERA (Flat UCB/PUCT tree search, cross-branch recombination,
  structured plan-and-rewrite mutations, and research-idea seeding) using
  installed coding-agent CLIs (agy, claude, codex) or local OpenAI-compatible
  endpoints (vLLM, Ollama) and isolated GPU-ready subprocess evaluators. Use
  whenever optimizing an algorithm, heuristic, kernel, simulation, packing,
  scheduling, or numerical solver through automated benchmark-driven code
  evolution: "evolve this algorithm", "run AlphaEvolve", "algo-evolve",
  "local-alphaevolve", "optimize this heuristic", "scaffold an evolution task",
  "resume evolution", "inspect evolution run". NOT for ordinary bug fixes,
  one-off refactors, prose editing, or tasks without an automated quantitative
  evaluator.
license: Apache-2.0
metadata:
  version: "0.3.0"
---

# Algo-Evolve: Unified AlphaEvolve + ERA Evolutionary Coding

## Overview

`algo-evolve` ("We Have AlphaEvolve At Home", Python package
`local_alphaevolve`) turns any problem with a quantitative Python evaluator
into a reproducible, checkpointed evolutionary search. It unifies:

- **AlphaEvolve** (Google DeepMind): island populations, MAP-Elites diversity,
  Pareto-front tracking, diagnostic feedback, and surgical `SEARCH/REPLACE`
  diffs.
- **Google Research ERA** (Aygün et al., 2025, `arXiv:2509.06503`; Brenner et
  al., 2026, `arXiv:2605.16191`): scale-invariant rank-normalized Flat
  UCB/PUCT tree search (`selection_strategy: puct | hybrid`), ancestor visit
  backpropagation, sibling-outcome memory, cross-branch recombination,
  `research_ideas` seeding, structured `<explanation>`/`<plan>`/`<rewrite>`
  full-block rewrites (`prompt_style: era_plan_rewrite | hybrid`), and an
  outer **Agent #1 Anti-Reward-Hacking Audit Loop**.

Instead of paid cloud API loops or heavy container orchestration, it drives
local coding-agent CLIs (`agy`, `claude`, `codex`) or local OpenAI-compatible
servers (`vLLM`, `Ollama`) as **pure stateless text/diff mutators** in
read-only temporary directories and evaluates candidates in isolated
subprocesses with process-group timeouts and per-worker `CUDA_VISIBLE_DEVICES`.

This skill is **harness-agnostic**: it works identically in Google Antigravity,
Claude Code, OpenAI Codex CLI, or any shell-capable agent via either the native
MCP server (`algo-evolve-mcp`) or the CLI (`algo-evolve`).

---

## Harness Adapter

| Capability | Google Antigravity | Claude Code | OpenAI Codex CLI | Fallback (any harness) |
|---|---|---|---|---|
| MCP tools | server `algo-evolve` | `mcp__algo-evolve__*` | server `algo-evolve` | CLI JSON mode (below) |
| `<ask-user>` | `ask_question` | `AskUserQuestion` | `request_user_input` | numbered markdown multiple-choice list with `(Recommended)` first |
| CLI runner | `algo-evolve run ...` | `algo-evolve run ...` | `algo-evolve run ...` | `uv run algo-evolve ...` |
| `<run-shell>` | `run_command` | `Bash` | `exec_command` | shell command |
| `<read-file>` / `<write-file>` | `read_file` / `write_file` / `edit_file` | `Read` / `Write` / `Edit` | `apply_patch` / shell | file read/write |

**Bootstrap (once per session):**

1. **Detect MCP tools.** Check whether `algo-evolve` tools (`ping`,
   `list_backends`, `list_models`, `manage_profiles`, `scaffold_task`,
   `validate_task`, `get_launch_questionnaire`, `configure_task`,
   `run_evolution`, `resume_evolution`, `inspect_run`, `get_best_program`) are
   available in your tool list. In Claude Code, deferred MCP tools can be
   loaded via `ToolSearch`.
2. **Call `ping`.** Confirm installed CLI mutators (`agy`, `claude`, `codex`),
   detected outer harness, and nested isolation status.
3. **If MCP tools are not registered yet**, use the identical code paths via
   CLI JSON mode:
   ```bash
   algo-evolve-mcp call ping '{}'
   algo-evolve-mcp call list_models '{}'
   algo-evolve-mcp call validate_task '{"task_dir": "path/to/task"}'
   ```
   Or invoke the primary CLI directly (`algo-evolve models`,
   `algo-evolve profiles`, `algo-evolve run ...`, and
   `algo-evolve inspect <run_dir>`). Legacy `local-alphaevolve` and
   `local-alphaevolve-mcp` remain available as backward-compatible aliases.

---

## MCP Tools

| Tool | Does | When to use |
|---|---|---|
| `ping()` | Health check, package version, `mcp` SDK status, outer harness detection, and available CLI backends | First call in every session |
| `list_backends()` | Detects `agy`, `claude`, `codex` executables plus `openai` and `mock` | Choosing or debugging mutator backends |
| `list_models(backend, api_base)` | Live-discovers vendor models, supported efforts, vendor default effort, and source across `agy`, `claude`, `codex`, and OpenAI `/models` | Populating exact model & effort choices |
| `manage_profiles(action, name, profile_data)` | Lists, shows, saves, or deletes reusable single-backend and ensemble presets in `~/.config/algo-evolve/profiles.yaml` | Reusing or managing launch presets across tasks |
| `scaffold_task(task_dir, name, problem_description, seed_code, evaluator_code, ..., research_ideas, selection_strategy, prompt_style)` | Writes validated `seed_program.py`, `evaluator.py`, and `config.yaml` (with optional ERA `research_ideas`, `selection_strategy`, and `prompt_style`) | Setting up a new evolutionary problem |
| `validate_task(task_dir)` | Checks config, `# EVOLVE-BLOCK-START/END`, Python syntax, and runs a 1-shot seed evaluation | Mandatory gate before configuring or running |
| `get_launch_questionnaire(task_dir, seed_runtime_seconds, round_number, selected_backends, api_base)` | Builds the dynamic 3-round launch menu tailored to saved profiles, installed CLIs, live `list_models` catalogs, ERA/Island presets, and seed eval speed | Mandatory before launch unless user already specified all parameters |
| `configure_task(task_dir, selections, overrides, dry_run, ..., profile, save_as_profile, selected_backends, api_base)` | Applies saved profile, 3-round selections, and overrides (auto-scaling effort timeouts and resolving `agy` effort variants), validates, optionally saves a profile, and atomically writes `config.yaml` | Persisting user launch choices before running |
| `run_evolution(task_dir, output_dir, iterations, backend, model, effort, workers, seed, max_wall_time_seconds, target_score, max_stagnant_iterations, ..., selection_strategy, prompt_style, research_ideas)` | Runs a checkpointed evolutionary search under iteration, wall-time, target-score, or stagnation budgets | Launching a bounded or open-ended search |
| `resume_evolution(run_dir, extra_iterations, backend, model, effort, max_wall_time_seconds, target_score, max_stagnant_iterations, ...)` | Restores exact archive/PUCT/RNG/engine checkpoint state and continues with updated budgets | Extending promising runs without losing state |
| `inspect_run(run_dir, top_k, max_recent_errors)` | Summarizes progress, best score/metrics, Pareto front, top candidates, per-arm `engine_performance` (latency & `reward_per_minute`), and failure diagnostics | Analyzing runs and guiding next iterations |
| `get_best_program(run_dir)` | Returns the best candidate's full source code, score, metrics, rationale, and diagnostics | Auditing or adopting the winning solution |

---

## When to Use

Use this skill when:
- You have a clear objective function and can write a fast, automated
  correctness + score evaluator (`evaluator.py`).
- You want iterative, hypothesis-driven algorithmic or heuristic discovery
  (combinatorial optimization, packing/scheduling, numerical methods, ML
  training tricks, custom kernels, scientific simulations).
- You want structured diagnostic feedback, scale-invariant PUCT tree
  backtracking, cross-branch recombination, Pareto tracking, or MAP-Elites
  diversity over a modest budget of high-intelligence LLM calls.

## When NOT to Use

Do **not** use this skill for:
- Ordinary software engineering, bug fixes, or feature edits where the
  solution is known directly.
- Tasks without an automated quantitative evaluator (never evolve against
  vague subjective judgment).
- One-off questions or small scripts that do not benefit from iterative search.

---

## Workflow

Follow these phases in order. Never skip Phase 3 (`validate_task`), Phase 4
(Interactive Pre-Launch Handover, unless the user supplied all launch
parameters upfront), or Phase 7 (Anti-Reward-Hacking Audit).

### Phase 1 — Formulate the Problem, Evaluator & Research Ideas

Before writing files, define:
1. **Mutable scope:** Isolate the exact algorithm or heuristic between
   `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END` in `seed_program.py`. Keep
   I/O, data loading, and verification outside the mutable block.
2. **Primary score (`score`, higher is better):** Scalar objective to maximize.
   Return `passed=False` and `score=float("-inf")` on any constraint violation.
3. **Rich diagnostics (`diagnostics`):** Return *actionable* failure and
   bottleneck feedback (e.g., exact overlapping pair, worst test case, memory
   or runtime breakdown). With low subscription budgets (5–30 iterations),
   diagnostic quality matters more than raw call count.
4. **Optional `research_ideas` (ERA seeding):** Brainstorm 2–5 distinct
   domain-grounded algorithmic hypotheses (e.g., spectral relaxation, dynamic
   programming, warm-started local search, Triton tiling) to seed early
   branches and break plateaus via `task_config.research_ideas`.
5. **Higher-is-better `metrics` & MAP-Elites `features`:** Every finite numeric
   entry in `metrics` is maximized on the Pareto front (use negated values like
   `neg_runtime_ms` for lower-is-better quantities).

### Phase 2 — Scaffold the Task

Call `scaffold_task(...)` (passing optional `research_ideas`,
`selection_strategy`, and `prompt_style`) or write `seed_program.py`,
`evaluator.py`, and `config.yaml` in a dedicated task directory:

- Keep `seed_program.py` clean, deterministic, and passing on its own.
- Implement `evaluate(program_path: str) -> dict` in `evaluator.py` returning:
  ```python
  {
      "passed": True,
      "score": 0.842,
      "metrics": {"efficiency": 0.842, "neg_runtime_ms": -12.4},
      "features": {"complexity": 0.35},
      "diagnostics": "Worst case: instance 4 (0.79 efficiency).",
  }
  ```
  (DeepMind's `{"scores_to_maximize": {...}}` dictionary format and standalone
  CLI evaluators printing JSON are also supported automatically.)

### Phase 3 — Validate Seed & Evaluator Gate

Call `validate_task(task_dir)` and inspect the returned `eval_result`:
- Confirm `ok: true`, `syntax_valid: true`, and `mutable_block_count >= 1`.
- Confirm the seed score is finite, deterministic across runs, and fast enough
  for the planned iteration budget (verify `runtime_seconds` vs
  `timeout_seconds`).
- Verify that a deliberately broken candidate would fail loudly rather than
  scoring high (guard against reward hacking!).

### Phase 4 — Interactive Pre-Launch Handover (`<HARD-GATE>`)

After `validate_task(task_dir)` passes, hand launch parameter choices cleanly
to the user across a dynamic 3-round flow before spending any LLM quota:

1. **Round 1 (`backend_routing` — Saved Profile, Backend & Routing):**
   Call `get_launch_questionnaire(task_dir, round_number=1, seed_runtime_seconds=eval_result["runtime_seconds"])`.
   Present Round 1 via `<ask-user>` (including any saved profiles from
   `~/.config/algo-evolve/profiles.yaml`, Cross-CLI Ensemble vs single CLI vs
   local OpenAI, and routing strategy), keeping the `(Recommended)` option
   first while allowing custom "Other" overrides.
   - If the user picks an existing saved profile, you may skip directly to
     Round 3 (`budget_search`) or `configure_task(..., profile="<name>")`.
2. **Round 2 (`model_effort` — Live Model & Effort Picker):**
   Call `get_launch_questionnaire(task_dir, round_number=2, selected_backends=[...], api_base=...)`
   (live-populated via `list_models` / `discovery.discover_models`):
   - **Single backend:** Present the live **Model** question (`Use vendor/CLI
     default (Recommended)` + top discovered vendor models showing exact
     `model_id`, `default_effort`, and `source`) and the **Effort** question
     filtered strictly to that backend's supported levels (`Vendor default
     (Recommended)` -> `effort: null`, plus explicit levels noting
     auto-scaled timeouts).
   - **Multi-backend ensemble:** Present the live concrete `fast` / `medium` /
     `frontier` role mapping built from discovered models (or use each CLI's
     default model / pass custom per-arm overrides via `configure_task`).
3. **Round 3 (`budget_search` — AlphaEvolve/ERA Budget, Search & Guardrails):**
   Call `get_launch_questionnaire(task_dir, round_number=3, seed_runtime_seconds=eval_result["runtime_seconds"])`
   and present via `<ask-user>` — featuring **`Hybrid Islands + ERA PUCT
   (Recommended)`** (`selection_strategy: hybrid`, `prompt_style: hybrid`),
   **`ERA Tree Search (PUCT + Recombination)`** (`selection_strategy: puct`,
   `prompt_style: era_plan_rewrite`), and classic Island/Parallel/Greedy
   presets — allowing custom overrides (e.g., `evolution.target_score`,
   `research_ideas`, `evaluator.python_bin`).
4. **Persist & optionally save profile:** Call
   `configure_task(task_dir, selections=..., overrides=..., selected_backends=..., profile=..., save_as_profile=...)`
   to validate, auto-scale effort timeouts, resolve `agy` effort variants,
   optionally save the backend/model/effort preset to
   `~/.config/algo-evolve/profiles.yaml`, and atomically update `config.yaml`.
5. Show a concise **3-line launch summary** (backend/ensemble, models &
   effort/routing, search strategy + budget/guardrails, exact `cli_command`)
   before invoking `run_evolution`.

Skip Phase 4 **only** when the user explicitly specified all launch parameters
(backend/profile, model/effort, search strategy, budget, and guardrails)
upfront.

### Phase 5 — Run Flexible-Budget, High-Intelligence Evolution

Choose the stopping criterion and search/prompt mode that fit your workload:
- **Search strategy (`--selection-strategy`):**
  - `hybrid` (default recommended): 50% scale-invariant ERA PUCT with
    non-ancestor cross-branch recombination, 50% island softmax.
  - `puct`: pure ERA Flat UCB/PUCT tree search with ancestor visit
    backpropagation.
  - `softmax`: classic AlphaEvolve island softmax.
- **Prompt style (`--prompt-style`):**
  - `hybrid` (recommended): uses surgical `SEARCH/REPLACE` diffs while
    improving, and switches to ERA `<explanation>`/`<plan>`/`<rewrite>`
    full-block rewrites on stagnation or `frontier_cadence` steps.
  - `era_plan_rewrite`: structured 3-part diagnosis, numbered plan, and full
    mutable-block rewrite every iteration.
  - `alphaevolve`: classic `SEARCH/REPLACE` diffing every iteration.
- **Wall-time, target-score, or stagnation budget:** Set `--unlimited`
  (`max_iterations: null`) with `--max-time 30m` (`max_wall_time_seconds`),
  `--target-score`, and/or `--max-stagnant` (`max_stagnant_iterations`).
- **Graceful interruption:** Pressing `Ctrl-C` (`SIGINT`/`SIGTERM`) finishes
  the active iteration atomically and writes `checkpoint.json` with
  `stop_reason: "interrupted"` so `--resume` continues seamlessly.
- Call `run_evolution(...)` via MCP or run via CLI:
  ```bash
  algo-evolve run \
    --task path/to/task \
    --output runs/my_experiment \
    --backend agy \
    --effort low \
    --selection-strategy hybrid \
    --prompt-style hybrid \
    --unlimited \
    --max-time 20m \
    --max-stagnant 10
  ```

### Phase 6 — Inspect Diagnostics, Pareto Front & Failure Modes

Call `inspect_run(run_dir)` (or `algo-evolve inspect <run_dir>`):
- Check `stats` (`accepted`, `failed_eval`, `patch_errors`, `syntax_errors`,
  `llm_errors`), `stop_reason`, and `stagnant_iterations`.
- Review `engine_performance` (per-arm `calls`, `accepted`,
  `avg_latency_seconds`, `mean_reward`, `reward_per_minute`, `best_score`) to
  verify which model/effort arms deliver the best score gain per wall-clock
  minute.
- Review `recent_errors`: if candidates repeatedly hit timeouts or the same
  constraint failure, tighten `problem_description` or enrich `evaluator.py`'s
  `diagnostics` before spending more iterations.
- Inspect `pareto_front` and `top_candidates` to see trade-offs (e.g., score vs
  `neg_runtime_ms`).

### Phase 7 — Outer Agent #1 Anti-Reward-Hacking Audit, Resume, or Adopt

Following the two-level **Outer Coding Agent <-> Tree Search** audit loop
(Brenner et al., 2026, `arXiv:2605.16191`, Fig. 2), **Agent #1 (you) must
adversarially audit the winning program before reporting or adopting it**:

1. Call `get_best_program(run_dir)` and read the full evolved source code,
   rationale, metrics, and diagnostics line by line.
2. **Audit for evaluator exploits & shortcuts:**
   - Did the candidate hardcode test inputs, cache/memoize benchmark seeds,
     bypass numerical tolerances, violate physical/domain invariants, skip work
     on edge cases, or overfit the training distribution?
   - Run an independent held-out check (fresh random seeds, larger sizes, or
     stricter conservation/feasibility checks).
3. **Branch on audit outcome:**
   - **Exploit / shortcut found:** Do **not** report the score as valid!
     Harden `evaluator.py` (close the loophole, add adversarial/held-out cases
     and explicit diagnostics), re-run `validate_task(task_dir)`, and relaunch
     a clean search.
   - **Valid & promising, room to improve:** Call
     `resume_evolution(run_dir, extra_iterations=10)` (or
     `algo-evolve run --resume <run_dir> --extra-iterations 10`) — exact
     archive, PUCT visit counts, sibling outcomes, and RNG state are restored.
   - **Valid & converged:** Adopt `best_program.py` and report both benchmark
     and held-out verification numbers.

---

## Hard Gates

<HARD-GATE>
Never launch `run_evolution` until `validate_task(task_dir)` returns `ok: true`
with a finite seed score and confirmed `# EVOLVE-BLOCK-START` /
`# EVOLVE-BLOCK-END` markers (unless `evolve_entire_file: true` is intentional).
</HARD-GATE>

<HARD-GATE>
Never launch `run_evolution` without completing Phase 4 (calling
`get_launch_questionnaire` across Rounds 1–3 with live `list_models` options
when choosing models/efforts, presenting via `<ask-user>`, and applying choices
with `configure_task`), unless the user explicitly supplied all launch
parameters upfront.
</HARD-GATE>

<HARD-GATE>
Never report or ship an evolved improvement until you have completed Phase 7
(reading `get_best_program(run_dir)` code line by line to rule out evaluator
exploits and verifying reported scores come directly from `evaluator.py` in
`checkpoint.json` / `trace.jsonl`). If a loophole is found, harden
`evaluator.py` and re-evaluate before making any performance claim.
</HARD-GATE>

---

## Installation

### Prerequisites: Coding-Agent CLIs (User-Installed Only)

`algo-evolve` (`local-alphaevolve`) **never bundles, downloads, or installs**
coding-agent CLIs (`agy`, `claude`, `codex`). Install and authenticate
whichever CLI(s) you plan to use separately via their own official installers,
or point `llm.backend: openai` at a local OpenAI-compatible server (`vLLM`,
`Ollama`). Use `ping()` or `list_backends()` to verify which CLIs are present.

### 1. One-Command Repo Install (Recommended)

```bash
git clone https://github.com/biprateep/we-have-alphaevolve-at-home.git
cd we-have-alphaevolve-at-home
bash scripts/install.sh --dry-run   # preview changes
bash scripts/install.sh             # install CLI+MCP, link skill, register MCP
```

### 2. Zero-Clone CLI + MCP Install (`uv tool install`)

```bash
uv tool install "git+https://github.com/biprateep/we-have-alphaevolve-at-home.git[mcp]"
algo-evolve --help
algo-evolve-mcp call ping '{}'
```

### 3. Manual MCP & Skill Paths (per Harness)

- **Google Antigravity:**
  - Skill: `~/.gemini/config/skills/algo-evolve` -> `<repo>/skills/algo-evolve`
  - MCP (`~/.gemini/config/mcp_config.json`): `"mcpServers"."algo-evolve"` with
    `"command": "algo-evolve-mcp"`, `"args": []`
- **Claude Code:**
  - Skill: `~/.claude/skills/algo-evolve` -> `<repo>/skills/algo-evolve`
  - MCP: `claude mcp add --scope user algo-evolve -- algo-evolve-mcp`
- **OpenAI Codex CLI:**
  - Skill: `~/.agents/skills/algo-evolve` -> `<repo>/skills/algo-evolve`
  - MCP (`~/.codex/config.toml`):
    ```toml
    [mcp_servers.algo-evolve]
    command = "algo-evolve-mcp"
    args = []
    ```

---

## Two-Level Decoupling & Pure-API CLI Isolation

`algo-evolve` cleanly separates **Agent #1 (outer orchestrator & auditor)**
from **Agent #2 (background code mutator)**:

- **Any-on-any (including same-on-same):** Drive `algo-evolve` from
  Antigravity, Claude Code, or Codex while *any* backend (`agy`, `claude`,
  `codex`, local `openai`, or a cross-CLI ensemble) — including `agy -> agy`,
  `claude -> claude`, or `codex -> codex` — performs background mutations.
- **Pure-API isolation (`isolate_harness: true`, default):** Strips parent
  nested-session env vars (`CLAUDECODE`, `CLAUDE_CODE_*`, `ANTIGRAVITY_*` while
  preserving app-data/auth, `CODEX_THREAD_ID`, `CODEX_SANDBOX*`, `CODEX_CI`),
  runs in an empty read-only `0o555` `cwd` with ephemeral `CODEX_HOME`,
  disables recursive MCP/tools/hooks/project-docs, and replaces the default
  coding-agent system prompt with a minimal pure-mutator prompt.

---

## Recommended Model & Effort Ensembles & Routing

Match your backend mix, reasoning effort (`default`, `none`, `minimal`, `low`,
`medium`, `high`, `xhigh`, `max`, `ultra`), and routing strategy (`weighted`,
`ucb1`, `discounted_ucb`, `tiered`) to your budget. Run `algo-evolve models`
(or `list_models()`) to inspect exact live models and vendor default efforts on
your machine, and save reusable combinations in
`~/.config/algo-evolve/profiles.yaml`:

| Budget | Recommended Mix | Strategy |
|---|---|---|
| **5–30 iterations** (subscription micro-burst) | Cross-CLI `agy (low)` + `claude (medium)` + `codex (high)` or 50/50 strong+frontier | `tiered` or `weighted` — cross-CLI diversity beats any single backend |
| **50–150 iterations** (medium search) | 60% fast (`tier: fast`, `low`) + 25% strong (`tier: medium`, `high`) + 15% frontier (`tier: frontier`, `xhigh`) | `tiered` — escalates on stagnation (`stagnation_escalation_steps`) or failure streaks, plus periodic `frontier_cadence` |
| **150–300+ iterations** (AlphaEvolve/ERA regime) | 70% fast (`cost_weight: 0.25`) + 20% strong (`cost_weight: 1.0`) + 10% frontier (`cost_weight: 4.0`) | `discounted_ucb` — non-stationary (`ucb_discount: 0.9`) cost-aware bandit |
| **Hybrid local GPU + frontier** | 70% local `openai` (vLLM/Ollama, `tier: fast`, `cost_weight: 0.1`) + 20% CLI strong + 10% CLI frontier | `tiered` or `discounted_ucb` |

---

## GPU & Local Endpoint Configuration

In `config.yaml`, point `evaluator.python_bin` at your GPU Python venv and pin
devices per worker via `worker_envs`:

```yaml
evaluator:
  evaluator_path: evaluator.py
  mode: auto
  python_bin: /path/to/cuda-venv/bin/python
  timeout_seconds: 120.0
  worker_envs:
    - CUDA_VISIBLE_DEVICES: "0"
    - CUDA_VISIBLE_DEVICES: "1"
```

---

## Anti-Patterns

- **Accepting high scores without auditing `best_program.py`.** Always run
  Phase 7 to catch evaluator loopholes, hardcoded seeds, or tolerance cheats.
- **Running 100 blind iterations before checking diagnostics.** Run 5–10
  iterations first, inspect `recent_errors` and `top_candidates`, and refine
  diagnostics before scaling up.
- **Too-wide mutable blocks.** Putting boilerplate or test harnesses inside the
  evolve block wastes tokens and invites accidental breakage.
- **Ignoring lower-is-better Pareto polarity.** Every finite numeric key in
  `eval_result.metrics` is maximized — negate latencies/errors (`neg_runtime_ms`).
- **Skipping `--resume`.** Never restart from scratch after a partial run when
  `resume_evolution` / `--resume` preserves exact archive, PUCT, and RNG state.

---

## Process Flow

```mermaid
flowchart TD
  ping["0. ping() / list_backends()"] --> formulate["1. Formulate objective, diagnostics & research_ideas"]
  formulate --> scaffold["2. scaffold_task()"]
  scaffold --> validate{{"3. validate_task() gate"}}
  validate -- "fail: fix seed/evaluator" --> scaffold
  validate -- "pass" --> handover{{"4. 3-Round Handover (list_models + get_launch_questionnaire + configure_task)"}}
  handover --> run["5. run_evolution(selection_strategy=hybrid, prompt_style=hybrid)"]
  run --> inspect["6. inspect_run()"]
  inspect -- "promising: need more search" --> resume["resume_evolution(extra_iterations=...)"]
  resume --> inspect
  inspect -- "ready to audit" --> audit{{"7. Agent #1 Anti-Reward-Hacking Audit"}}
  audit -- "exploit found: harden evaluator.py" --> formulate
  audit -- "verified clean" --> adopt["Adopt best_program.py"]
```
