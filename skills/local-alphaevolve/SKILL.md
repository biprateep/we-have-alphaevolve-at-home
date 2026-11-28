---
name: local-alphaevolve
description: >-
  Run local, CLI-first evolutionary coding loops inspired by AlphaEvolve using
  installed coding-agent CLIs (agy, claude, codex) or local OpenAI-compatible
  endpoints (vLLM, Ollama) and isolated GPU-ready subprocess evaluators. Use
  whenever optimizing an algorithm, heuristic, kernel, simulation, packing,
  scheduling, or numerical solver through automated benchmark-driven code
  evolution: "evolve this algorithm", "run AlphaEvolve", "local-alphaevolve",
  "optimize this heuristic", "scaffold an evolution task", "resume evolution",
  "inspect evolution run". NOT for ordinary bug fixes, one-off refactors,
  prose editing, or tasks without an automated quantitative evaluator.
license: Apache-2.0
metadata:
  version: "0.1.0"
---

# Local AlphaEvolve: CLI-First Evolutionary Coding

## Overview

`local-alphaevolve` ("We Have AlphaEvolve At Home") turns any problem with a
quantitative Python evaluator into a reproducible, checkpointed evolutionary
search. Instead of paid cloud API loops or heavy container orchestration, it
drives local coding-agent CLIs (`agy`, `claude`, `codex`) or local
OpenAI-compatible servers (`vLLM`, `Ollama`) as **pure text/diff mutators** in
read-only temporary directories, evaluates candidate programs in isolated
subprocesses (with process-group timeouts and per-worker `CUDA_VISIBLE_DEVICES`
support), and maintains an Island + MAP-Elites + Pareto archive with exact
checkpoint resumption.

This skill is **harness-agnostic**: it works identically in Google Antigravity,
Claude Code, OpenAI Codex CLI, or any shell-capable agent via either the native
MCP server (`local-alphaevolve-mcp`) or the CLI (`local-alphaevolve`).

---

## Harness Adapter

| Capability | Google Antigravity | Claude Code | OpenAI Codex CLI | Fallback (any harness) |
|---|---|---|---|---|
| MCP tools | server `local-alphaevolve` | `mcp__local-alphaevolve__*` | server `local-alphaevolve` | CLI JSON mode (below) |
| `<ask-user>` | `ask_question` | `AskUserQuestion` | `request_user_input` | numbered markdown multiple-choice list with `(Recommended)` first |
| CLI runner | `local-alphaevolve run ...` | `local-alphaevolve run ...` | `local-alphaevolve run ...` | `uv run local-alphaevolve ...` |
| `<run-shell>` | `run_command` | `Bash` | `exec_command` | shell command |
| `<read-file>` / `<write-file>` | `read_file` / `write_file` / `edit_file` | `Read` / `Write` / `Edit` | `apply_patch` / shell | file read/write |

**Bootstrap (once per session):**

1. **Detect MCP tools.** Check whether `local-alphaevolve` tools (`ping`,
   `list_backends`, `scaffold_task`, `validate_task`,
   `get_launch_questionnaire`, `configure_task`, `run_evolution`,
   `resume_evolution`, `inspect_run`, `get_best_program`) are available in your
   tool list. In Claude Code, deferred MCP tools can be loaded via `ToolSearch`.
2. **Call `ping`.** Confirm installed CLI mutators (`agy`, `claude`, `codex`)
   and select a backend that is actually present on `PATH`.
3. **If MCP tools are not registered yet**, use the identical code paths via
   CLI JSON mode:
   ```bash
   local-alphaevolve-mcp call ping '{}'
   local-alphaevolve-mcp call validate_task '{"task_dir": "path/to/task"}'
   ```
   Or invoke the primary CLI directly (`local-alphaevolve run ...` and
   `local-alphaevolve inspect <run_dir>`).

---

## MCP Tools

| Tool | Does | When to use |
|---|---|---|
| `ping()` | Health check, package version, `mcp` SDK status, and available CLI backends | First call in every session |
| `list_backends()` | Detects `agy`, `claude`, `codex` executables plus `openai` and `mock` | Choosing or debugging mutator backends |
| `scaffold_task(task_dir, name, problem_description, seed_code, evaluator_code, ...)` | Writes validated `seed_program.py`, `evaluator.py`, and `config.yaml` | Setting up a new evolutionary problem |
| `validate_task(task_dir)` | Checks config, `# EVOLVE-BLOCK-START/END`, Python syntax, and runs a 1-shot seed evaluation | Mandatory gate before configuring or running |
| `get_launch_questionnaire(task_dir, seed_runtime_seconds, round_number)` | Builds the 2-round harness-agnostic launch menu tailored to installed CLIs and seed eval speed | Mandatory before launch unless user already specified all parameters |
| `configure_task(task_dir, selections, overrides, dry_run)` | Applies questionnaire selections and custom dotted/nested overrides, validates, and atomically writes `config.yaml` | Persisting user launch choices before running |
| `run_evolution(task_dir, output_dir, iterations, backend, model, effort, workers, seed, max_wall_time_seconds, target_score, max_stagnant_iterations, ...)` | Runs a checkpointed evolutionary search under iteration, wall-time, target-score, or stagnation budgets | Launching a bounded or open-ended search |
| `resume_evolution(run_dir, extra_iterations, backend, model, effort, max_wall_time_seconds, target_score, max_stagnant_iterations, ...)` | Restores exact archive/RNG/engine checkpoint state and continues with updated budgets | Extending promising runs without losing state |
| `inspect_run(run_dir, top_k, max_recent_errors)` | Summarizes progress, best score/metrics, Pareto front, top candidates, and failure diagnostics | Analyzing runs and guiding next iterations |
| `get_best_program(run_dir)` | Returns the best candidate's full source code, score, metrics, rationale, and diagnostics | Reading or adopting the winning solution |

---

## When to Use

Use this skill when:
- You have a clear objective function and can write a fast, automated
  correctness + score evaluator (`evaluator.py`).
- You want iterative, hypothesis-driven algorithmic or heuristic discovery
  (combinatorial optimization, packing/scheduling, numerical methods, ML
  training tricks, custom kernels, scientific simulations).
- You want structured diagnostic feedback, multi-objective Pareto tracking, or
  MAP-Elites diversity over a modest budget of high-intelligence LLM calls.

## When NOT to Use

Do **not** use this skill for:
- Ordinary software engineering, bug fixes, or feature edits where the
  solution is known directly.
- Tasks without an automated quantitative evaluator (never evolve against
  vague subjective judgment).
- One-off questions or small scripts that do not benefit from iterative search.

---

## Workflow

Follow these phases in order. Never skip Phase 3 (`validate_task`) or Phase 4
(Interactive Pre-Launch Handover, unless the user supplied all launch
parameters upfront).

### Phase 1 — Formulate the Problem & Evaluator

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
4. **Optional diversity features (`features`) & secondary metrics (`metrics`):**
   Populate `metrics` for Pareto-front tracking and `features` (paired with
   `archive.feature_bins` in `config.yaml`) for MAP-Elites diversity.

### Phase 2 — Scaffold the Task

Call `scaffold_task(...)` (or write `seed_program.py`, `evaluator.py`, and
`config.yaml` in a dedicated task directory):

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
to the user before spending any LLM quota:

1. Call `get_launch_questionnaire(task_dir, seed_runtime_seconds=eval_result["runtime_seconds"])`.
2. Present **Round 1 (`Backend, Model/Effort & Routing`)** via `<ask-user>`,
   keeping the `(Recommended)` option first while allowing custom "Other"
   overrides (e.g., custom `llm.model` or `llm.api_base`).
3. Present **Round 2 (`AlphaEvolve Budget, Search & Guardrails`)** via
   `<ask-user>`, keeping the `(Recommended)` option first while allowing custom
   "Other" overrides (e.g., `evolution.target_score`, `evaluator.python_bin`,
   `evaluator.worker_envs`).
4. Call `configure_task(task_dir, selections=..., overrides=...)` to validate
   and atomically update `config.yaml`.
5. Show a concise **3-line launch summary** (backend/ensemble & routing,
   stopping budget & guardrails, exact `cli_command`) before invoking
   `run_evolution`.

Skip Phase 4 **only** when the user explicitly specified all launch parameters
(backend/ensemble, effort/routing, budget, and guardrails) upfront.

### Phase 5 — Run Flexible-Budget, High-Intelligence Evolution

Choose the stopping criterion that matches your workload instead of guessing a
fixed iteration count:
- **Short diagnostic burst (recommended first):** `iterations=5..15` using a
  high-reasoning backend (`agy`, `claude`, `codex`, or local `openai`).
- **Wall-time or target-score budget:** Set `--unlimited` (`max_iterations:
  null`) with `--max-time 30m` (`max_wall_time_seconds`), `--target-score`,
  and/or `--max-stagnant` (`max_stagnant_iterations`).
- **Graceful interruption:** Pressing `Ctrl-C` (`SIGINT`/`SIGTERM`) finishes
  the active iteration atomically and writes `checkpoint.json` with
  `stop_reason: "interrupted"` so `--resume` continues seamlessly.
- Call `run_evolution(...)` via MCP or run via CLI:
  ```bash
  local-alphaevolve run \
    --task path/to/task \
    --output runs/my_experiment \
    --backend agy \
    --effort high \
    --unlimited \
    --max-time 20m \
    --max-stagnant 10
  ```
- For rapid dry-run verification of your evaluator and pipeline before spending
  any LLM quota, test with `--backend mock`.

### Phase 6 — Inspect Diagnostics, Pareto Front & Failure Modes

Call `inspect_run(run_dir)` (or `local-alphaevolve inspect <run_dir>`):
- Check `stats` (`accepted`, `failed_eval`, `patch_errors`, `syntax_errors`,
  `llm_errors`).
- Review `recent_errors`: if candidates repeatedly hit timeouts or the same
  constraint failure, tighten `problem_description` or enrich `evaluator.py`'s
  `diagnostics` before spending more iterations.
- Inspect `pareto_front` and `top_candidates` to see trade-offs (e.g., score vs
  `neg_runtime_ms`).

### Phase 7 — Resume, Refine, or Adopt

- **Promising trajectory:** Call `resume_evolution(run_dir, extra_iterations=10)`
  (or `local-alphaevolve run --resume <run_dir> --extra-iterations 10`). Exact
  archive, island, MAP-Elites, and RNG state are restored from `checkpoint.json`.
- **Ready to adopt:** Call `get_best_program(run_dir)` to retrieve the full
  winning code, metrics, rationale, and `best_program.py` path, then run an
  independent held-out validation check before shipping it.

---

## Hard Gates

<HARD-GATE>
Never launch `run_evolution` until `validate_task(task_dir)` returns `ok: true`
with a finite seed score and confirmed `# EVOLVE-BLOCK-START` /
`# EVOLVE-BLOCK-END` markers (unless `evolve_entire_file: true` is intentional).
</HARD-GATE>

<HARD-GATE>
Never launch `run_evolution` without completing Phase 4 (calling
`get_launch_questionnaire`, presenting Round 1 and Round 2 via `<ask-user>`,
and applying the choices with `configure_task`), unless the user explicitly
supplied all launch parameters upfront.
</HARD-GATE>

<HARD-GATE>
Never report an evolved improvement unless it comes directly from the recorded
`evaluator.py` output in `checkpoint.json` / `trace.jsonl` (via `inspect_run`
or `get_best_program`). If an evolved candidate exploits a loophole in the
evaluator, treat the score as invalid, harden `evaluator.py`, and re-evaluate.
</HARD-GATE>

---

## Installation

### Prerequisites: Coding-Agent CLIs (User-Installed Only)

`local-alphaevolve` **never bundles, downloads, or installs** coding-agent CLIs
(`agy`, `claude`, `codex`). Install and authenticate whichever CLI(s) you plan
to use separately via their own official installers, or point `llm.backend:
openai` at a local OpenAI-compatible server (`vLLM`, `Ollama`). Use `ping()` or
`list_backends()` to verify which CLIs are present on `PATH`.

### 1. Install Package & CLI / MCP Entry Points

Install from the repository (or local checkout) with `uv`:

```bash
# Install both the CLI (`local-alphaevolve`) and MCP server (`local-alphaevolve-mcp`)
uv tool install "git+https://github.com/biprateep/we-have-alphaevolve-at-home.git[mcp]"

# Or from a local clone:
cd /path/to/local-alphaevolve
uv tool install --editable ".[mcp]"
```

Verify installation:

```bash
local-alphaevolve --help
local-alphaevolve-mcp call ping '{}'
```

### 2. Register the MCP Server

- **Google Antigravity** (`~/.gemini/config/mcp_config.json`):
  Add under `"mcpServers"`:
  ```json
  {
    "mcpServers": {
      "local-alphaevolve": {
        "command": "local-alphaevolve-mcp",
        "args": []
      }
    }
  }
  ```
- **Claude Code**:
  ```bash
  claude mcp add --scope user local-alphaevolve -- local-alphaevolve-mcp
  ```
- **OpenAI Codex CLI** (`~/.codex/config.toml`):
  ```toml
  [mcp_servers.local-alphaevolve]
  command = "local-alphaevolve-mcp"
  args = []
  ```

### 3. Install the Skill

Symlink or copy `skills/local-alphaevolve` into your harness's skills folder:

```bash
# Google Antigravity
ln -s /path/to/local-alphaevolve/skills/local-alphaevolve ~/.gemini/config/skills/local-alphaevolve

# Claude Code
ln -s /path/to/local-alphaevolve/skills/local-alphaevolve ~/.claude/skills/local-alphaevolve

# OpenAI Codex CLI
ln -s /path/to/local-alphaevolve/skills/local-alphaevolve ~/.codex/skills/local-alphaevolve
```

---

## Two-Level Decoupling & Pure-API CLI Isolation

`local-alphaevolve` cleanly separates **Agent #1 (outer orchestrator)** from
**Agent #2 (background code mutator)**:

- **Any-on-any (including same-on-same):** You can drive `local-alphaevolve`
  from Antigravity, Claude Code, or Codex (via MCP or CLI) while *any* backend
  (`agy`, `claude`, `codex`, local `openai`, or a mixed ensemble) — including
  `agy -> agy`, `claude -> claude`, or `codex -> codex` — performs background
  mutations.
- **Pure-API isolation (`isolate_harness: true`, default):** Every background
  CLI call is stripped down to behave like a stateless LLM API call:
  - **Nested-session env sanitization:** Strips parent-harness nesting and
    session env vars (`CLAUDECODE`, `CLAUDE_CODE_*`, `ANTIGRAVITY_*` while
    preserving auth/app-data paths, `CODEX_THREAD_ID`, `CODEX_SANDBOX*`,
    `CODEX_CI`) so nested invocations never fail or pollute parent sessions.
  - **Read-only empty `cwd` + ephemeral config:** Runs inside a fresh empty
    `0o555` directory so project files cannot be read or modified, with
    ephemeral `CODEX_HOME` (symlinking auth only) and `--strict-mcp-config` /
    `--setting-sources ""` / `--disable-slash-commands` / `--sandbox` to block
    recursive MCP loading, tools, hooks, and `CLAUDE.md`/`AGENTS.md`
    inheritance.
  - **Minimal pure-mutator system prompt:** Replaces the default coding-agent
    system prompt (where supported by the CLI) with a concise AlphaEvolve-style
    code-diff mutator instruction.

---

## Recommended Model & Effort Ensembles & Routing

Match your backend mix, reasoning effort (`minimal`, `low`, `medium`, `high`,
`xhigh`, `max`), and routing strategy (`weighted`, `ucb1`, `discounted_ucb`,
`tiered`) to your budget:

| Budget | Recommended Mix | Strategy |
|---|---|---|
| **5–30 iterations** (subscription micro-burst) | 50% strong (`effort: high`) + 50% frontier (`effort: high`/`xhigh`) | `weighted` — diagnostic intelligence per call dominates raw sample count |
| **50–150 iterations** (medium search) | 60% fast (`tier: fast`, `low`) + 25% strong (`tier: medium`, `high`) + 15% frontier (`tier: frontier`, `xhigh`) | `tiered` — stays on fast/cheap arms while improving, escalates to `medium`/`frontier` on stagnation (`stagnation_escalation_steps`) or failure streaks, plus periodic `frontier_cadence` checks |
| **150–300+ iterations** (AlphaEvolve regime) | 70% fast (`cost_weight: 0.25`) + 20% strong (`cost_weight: 1.0`) + 10% frontier (`cost_weight: 4.0`) | `discounted_ucb` — non-stationary (`ucb_discount: 0.9`) cost-aware bandit that adapts as easy gains saturate |
| **Hybrid local GPU + frontier** | 70% local `openai` (vLLM/Ollama on local GPU, `tier: fast`, `cost_weight: 0.1`) + 20% CLI strong + 10% CLI frontier | `tiered` or `discounted_ucb` — high throughput with frontier breakthroughs |

---

## GPU & Local Endpoint Configuration

In `config.yaml`, `local-alphaevolve` supports arbitrary scientific Python
environments and multi-GPU worker pools out of the box:

```yaml
evaluator:
  evaluator_path: evaluator.py
  mode: auto
  python_bin: /path/to/cuda-venv/bin/python
  timeout_seconds: 120.0
  worker_envs:
    - CUDA_VISIBLE_DEVICES: "0"
    - CUDA_VISIBLE_DEVICES: "1"

llm:
  backend: openai
  api_base: http://localhost:8000/v1
  model: Qwen/Qwen2.5-Coder-32B-Instruct
  api_key_env: OPENAI_API_KEY
```

Set `evolution.max_workers: 2` to dispatch concurrent evaluations pinned cleanly
to GPU 0 and GPU 1.

---

## Anti-Patterns

- **Running 100 blind iterations before checking diagnostics.** Run 5–10
  iterations first, inspect `recent_errors` and `top_candidates`, and refine
  diagnostics before scaling up.
- **Reward-hackable evaluators.** Always verify constraints (shapes, bounds,
  determinism, held-out test cases) inside `evaluator.py` and keep evaluation
  code outside `# EVOLVE-BLOCK-START/END`.
- **Too-wide mutable blocks.** Putting boilerplate or test harnesses inside the
  evolve block wastes tokens and invites accidental breakage.
- **Ignoring timeouts or OOMs.** Set realistic `evaluator.timeout_seconds`;
  hung child processes are killed by process group, but repeated timeouts waste
  evolution budget.
- **Skipping `--resume`.** Never restart from scratch after a partial run when
  `resume_evolution` / `--resume` preserves exact archive and RNG state.

---

## Process Flow

```mermaid
flowchart TD
  ping["0. ping() / list_backends()"] --> formulate["1. Formulate objective, constraints & diagnostics"]
  formulate --> scaffold["2. scaffold_task()"]
  scaffold --> validate{{"3. validate_task() gate"}}
  validate -- "fail: fix seed/evaluator" --> scaffold
  validate -- "pass" --> handover{{"4. get_launch_questionnaire() + <ask-user> + configure_task()"}}
  handover --> run["5. run_evolution()"]
  run --> inspect["6. inspect_run()"]
  inspect -- "promising: need more search" --> resume["resume_evolution(extra_iterations=...)"]
  resume --> inspect
  inspect -- "diagnostics unclear / loophole" --> formulate
  inspect -- "converged" --> best["7. get_best_program() + held-out check"]
```
