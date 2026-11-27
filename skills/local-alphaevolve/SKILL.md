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
| CLI runner | `local-alphaevolve run ...` | `local-alphaevolve run ...` | `local-alphaevolve run ...` | `uv run local-alphaevolve ...` |
| `<run-shell>` | `run_command` | `Bash` | `exec_command` | shell command |
| `<read-file>` / `<write-file>` | `read_file` / `write_file` / `edit_file` | `Read` / `Write` / `Edit` | `apply_patch` / shell | file read/write |

**Bootstrap (once per session):**

1. **Detect MCP tools.** Check whether `local-alphaevolve` tools (`ping`,
   `scaffold_task`, `validate_task`, `run_evolution`, `resume_evolution`,
   `inspect_run`, `get_best_program`, `list_backends`) are available in your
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
| `validate_task(task_dir)` | Checks config, `# EVOLVE-BLOCK-START/END`, Python syntax, and runs a 1-shot seed evaluation | Mandatory gate before every run |
| `run_evolution(task_dir, output_dir, iterations, backend, model, effort, workers, seed, ...)` | Runs a checkpointed evolutionary search and returns summary, Pareto front, and recent errors | Launching a bounded search budget |
| `resume_evolution(run_dir, extra_iterations, backend, model, effort, ...)` | Restores exact archive/RNG/engine checkpoint state and continues for `+N` iterations | Extending promising runs without losing state |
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

Follow these phases in order. Never skip Phase 3 (`validate_task`).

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
      "metrics": {"efficiency": 0.842, "runtime_ms": 12.4},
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

### Phase 4 — Run Low-Budget, High-Intelligence Evolution

Prefer **short, inspectable bursts** over blind long runs:
- Start with `iterations=5` to `15` using a high-reasoning backend
  (e.g., `backend="agy"`, `effort="high"` or `"xhigh"`, or `claude`/`codex`,
  or a local vLLM/Ollama `openai` endpoint).
- Call `run_evolution(...)` via MCP or run via CLI:
  ```bash
  local-alphaevolve run \
    --task path/to/task \
    --output runs/my_experiment \
    --backend agy \
    --effort high \
    --iterations 10
  ```
- For rapid dry-run verification of your evaluator and pipeline before spending
  any LLM quota, test with `--backend mock`.

### Phase 5 — Inspect Diagnostics, Pareto Front & Failure Modes

Call `inspect_run(run_dir)` (or `local-alphaevolve inspect <run_dir>`):
- Check `stats` (`accepted`, `failed_eval`, `patch_errors`, `syntax_errors`,
  `llm_errors`).
- Review `recent_errors`: if candidates repeatedly hit timeouts or the same
  constraint failure, tighten `problem_description` or enrich `evaluator.py`'s
  `diagnostics` before spending more iterations.
- Inspect `pareto_front` and `top_candidates` to see trade-offs (e.g., score vs
  runtime).

### Phase 6 — Resume, Refine, or Adopt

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

## Recommended Model & Effort Ensembles

Match your backend mix and reasoning effort (`minimal`, `low`, `medium`,
`high`, `xhigh`, `max`) to your iteration budget (modeled on DeepMind
AlphaEvolve's fast/strong/frontier weighting):

| Budget | Recommended Mix | Strategy |
|---|---|---|
| **5–30 iterations** (subscription micro-burst) | 50% strong (`effort: high`) + 50% frontier (`effort: high`/`xhigh`) | `weighted` — diagnostic intelligence per call dominates raw sample count |
| **50–150 iterations** (medium search) | 60% fast (`low`/`medium`) + 25% strong (`high`) + 15% frontier (`high`/`xhigh`) | `weighted` (or `ucb1` for ≥ 80 iterations) |
| **150–300+ iterations** (AlphaEvolve regime) | 70% fast (`low`) + 20% strong (`medium`/`high`) + 10% frontier (`high`/`xhigh`) | `ucb1` bandit across ensemble members |
| **Hybrid local GPU + frontier** | 70% local `openai` (vLLM/Ollama on local GPU) + 20% CLI strong + 10% CLI frontier | `ucb1` — high throughput with frontier breakthroughs |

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
  validate -- "pass" --> run["4. run_evolution(iterations=5..15)"]
  run --> inspect["5. inspect_run()"]
  inspect -- "promising: need more search" --> resume["resume_evolution(extra_iterations=...)"]
  resume --> inspect
  inspect -- "diagnostics unclear / loophole" --> formulate
  inspect -- "converged" --> best["6. get_best_program() + held-out check"]
```
