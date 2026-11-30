# We Have AlphaEvolve At Home (`algo-evolve` / `local-alphaevolve`)

A lightweight, local-first, CLI-native evolutionary coding harness unifying
Google DeepMind's
[AlphaEvolve](https://arxiv.org/abs/2506.13131)
(`google-deepmind/alphaevolve`, Apache 2.0) and Google Research's **ERA**
(Evolutionary Research Agent; Aygün et al., 2025,
[`arXiv:2509.06503`](https://arxiv.org/abs/2509.06503); Brenner et al., 2026,
[`arXiv:2605.16191`](https://arxiv.org/abs/2605.16191)).

## Unified AlphaEvolve + Google Research ERA Architecture

`algo-evolve` (Python package `local_alphaevolve`, with backward-compatible
`local-alphaevolve` and `local-alphaevolve-mcp` CLI aliases) runs reproducible
evolutionary discovery on local workstations and GPU nodes without Docker or
paid per-token cloud API keys:

- **AlphaEvolve foundations:** Preserves DeepMind's `# EVOLVE-BLOCK-START` /
  `# EVOLVE-BLOCK-END` markers, surgical `SEARCH/REPLACE` diffs, island
  populations with ring migration, MAP-Elites feature grids, Pareto-front
  tracking, and `scores_to_maximize` evaluator return dictionaries (plus full
  block replacement and JSON-schema output).
- **Google Research ERA tree search & recombination (`v0.2.0`):**
  - **Scale-invariant Flat UCB / PUCT (`--selection-strategy puct|hybrid`):**
    Normalizes archive scores by rank (`rank / (n - 1)`) and selects parents via
    PUCT (`--puct-c`) with ancestor visit backpropagation, failed-expansion
    visit updates (`puct_backprop_on_failure`), and parallel virtual loss
    (`max_workers > 1`) so concurrent workers explore distinct branches.
  - **Cross-branch recombination:** Samples high-rank and Pareto-front
    inspirations from non-ancestor/non-descendant lineages to synthesize
    complementary algorithmic ideas.
  - **Sibling-outcome memory:** Feeds concise summaries of up to 3 prior
    attempts from the exact same parent (`rationale -> score/error`) into the
    mutation prompt so search stops repeating dead ends.
  - **Structured plan-and-rewrite prompts (`--prompt-style era_plan_rewrite|hybrid`):**
    Supports ERA `<explanation>` / `<plan>` / `<rewrite>` full-block rewrites
    alongside AlphaEvolve `SEARCH/REPLACE` diffs; `hybrid` automatically
    escalates to `era_plan_rewrite` on stagnation or `frontier_cadence` steps.
  - **Research hypothesis seeding (`research_ideas`):** Injects user- or
    agent-supplied hypotheses on early iterations and stagnation plateaus.
  - **Outer Agent #1 Anti-Reward-Hacking Audit Loop:** Built into
    [`skills/algo-evolve/SKILL.md`](skills/algo-evolve/SKILL.md) so the outer
    coding agent audits winning solutions for evaluator shortcuts and hardens
    the evaluator across rounds.
- **CLI-first LLM mutators & live model discovery (`v0.3.0`):** Drives local
  subscription coding-agent CLIs (`agy`, `claude`, `codex`) as stateless
  pure-API mutators in read-only empty directories alongside local
  OpenAI-compatible HTTP servers (`vLLM`, `Ollama`, DGX Spark) and weighted /
  UCB1 / discounted UCB / tiered ensembles. Discovers live models and supported
  reasoning efforts (`algo-evolve models`, MCP `list_models`), supports
  reusable user profiles (`~/.config/algo-evolve/profiles.yaml`, `--profile`),
  scales call timeouts automatically by effort (`120s`–`300s`), and reports
  per-arm latency and `reward_per_minute` telemetry in `algo-evolve inspect`.
- **GPU-ready subprocess evaluation:** Isolated subprocesses with custom
  `python_bin` interpreters, strict process-group wall-clock timeouts, crash/OOM
  isolation, and per-worker `CUDA_VISIBLE_DEVICES`.
- **Bit-exact checkpoint & resume:** Atomic `checkpoint.json` snapshots archive
  populations, PUCT visit counts, MAP-Elites cells, RNG state, prompt sampler
  state, engine state, tried research-idea counts, and per-parent sibling
  outcomes.

### Attribution

- The evolutionary paradigm, `# EVOLVE-BLOCK` markers, and
  `examples/circle_packing` seed/evaluator structure are inspired by Google
  DeepMind's `alphaevolve` (Copyright 2026 Google LLC, Apache License 2.0).
- Rank-normalized Flat UCB/PUCT tree search, ancestor backpropagation, virtual
  loss, sibling-outcome prompts, `<explanation>`/`<plan>`/`<rewrite>` parsing,
  and the outer anti-reward-hacking loop are adapted in part from Google
  Research's ERA (Aygün et al., 2025, `arXiv:2509.06503`; Brenner et al., 2026,
  `arXiv:2605.16191`; Copyright 2026 Google LLC, Apache License 2.0).

## Quickstart

### Prerequisites (User-Installed Coding CLIs)

`algo-evolve` runs offline out of the box using `--backend mock` or against any
local OpenAI-compatible HTTP endpoint (`vLLM`, `Ollama`, etc.).

If you use a CLI backend (`agy`, `claude`, or `codex`), that CLI is a
**strictly user-installed prerequisite** — `algo-evolve` / `local-alphaevolve`
and `scripts/install.sh` **never bundle, download, install, or modify**
coding-agent CLIs on your behalf. Install and authenticate whichever CLI(s) you
use separately through their official installers:

- `agy` (Google Antigravity CLI)
- `claude` (Claude Code CLI)
- `codex` (OpenAI Codex CLI)

### 1. One-Command Install (Recommended: CLI + Skill + MCP)

See [`INSTALL.md`](INSTALL.md) for the full installation and release guide. To
install the editable package with `[mcp]`, symlink `skills/algo-evolve`, and
register the `algo-evolve` MCP server for detected harnesses:

```bash
git clone https://github.com/biprateep/we-have-alphaevolve-at-home.git
cd we-have-alphaevolve-at-home

# Preview every planned symlink and MCP config edit without writing to disk:
bash scripts/install.sh --dry-run

# Install CLI + MCP extra, link skills/algo-evolve, and register MCP:
bash scripts/install.sh
```

Useful installer flags: `--harness agy|claude|codex|all`, `--with-mcp` /
`--skip-mcp`, `--dry-run`, and `--uninstall`. For a zero-clone CLI + MCP install
via `uv tool`:

```bash
uv tool install "git+https://github.com/biprateep/we-have-alphaevolve-at-home.git@v0.3.0[mcp]"
```

For local development inside a clone:

```bash
uv sync --dev
```

### 2. Run an Offline Smoke Test (`--backend mock`)

```bash
uv run algo-evolve run \
  --task examples/bin_packing \
  --output runs/bin_packing_mock \
  --backend mock \
  --iterations 4
```

Inspect the run summary and best program path:

```bash
uv run algo-evolve inspect runs/bin_packing_mock
```

*(Backward-compatible `local-alphaevolve` and `local-alphaevolve-mcp` commands
remain installed as aliases for `algo-evolve` and `algo-evolve-mcp`.)*

### 3. Unified ERA + AlphaEvolve Search Flags

Control archive selection, PUCT exploration, and prompt style directly from the
CLI or in `config.yaml`:

```bash
# Hybrid Islands + ERA PUCT tree search with hybrid diff/plan-rewrite prompts
uv run algo-evolve run \
  --task examples/circle_packing \
  --output runs/circle_packing_era \
  --backend agy \
  --selection-strategy hybrid \
  --puct-c 1.0 \
  --prompt-style hybrid \
  --iterations 20

# Pure ERA tree search (PUCT + cross-branch recombination + plan/rewrite)
uv run algo-evolve run \
  --task examples/circle_packing \
  --output runs/circle_packing_puct \
  --backend agy \
  --selection-strategy puct \
  --puct-c 1.25 \
  --prompt-style era_plan_rewrite \
  --iterations 20
```

### 4. Flexible Budgets & Graceful Resume

Stop evolution by iteration count, wall-clock time, target score, stagnation
patience, or `Ctrl-C` (`SIGINT`/`SIGTERM`), then resume from the exact atomic
checkpoint:

```bash
# Run without a fixed iteration cap, stopping on 15m wall time, target score,
# or 10 stagnant iterations (Ctrl-C finishes the active step and checkpoints)
uv run algo-evolve run \
  --task examples/circle_packing \
  --output runs/circle_packing_flex \
  --backend agy \
  --selection-strategy hybrid \
  --prompt-style hybrid \
  --unlimited \
  --max-time 15m \
  --target-score 2.05 \
  --max-stagnant 10

# Continue an existing run with extra iterations (exact RNG, PUCT & sibling state)
uv run algo-evolve run \
  --resume runs/bin_packing_mock \
  --extra-iterations 4
```

You can also pass `--iterations <total>` to extend the total iteration budget,
or override `--max-time` (plain seconds or `s`/`m`/`h`/`d` suffixes),
`--target-score`, `--max-stagnant`, `--ensemble-strategy`,
`--selection-strategy`, `--puct-c`, and `--prompt-style` on `--resume`.

### 5. Run Live with `agy` (Default Backend)

```bash
uv run algo-evolve run \
  --task examples/bin_packing \
  --output runs/bin_packing_agy \
  --backend agy \
  --effort medium \
  --iterations 10
```

### 6. Live Model Discovery & Reusable Profiles

Inspect live available models, supported reasoning effort levels, and vendor
defaults across your installed CLIs or local OpenAI-compatible endpoint:

```bash
# Discover models across all backends (or filter with --backend agy|claude|codex|openai)
uv run algo-evolve models
uv run algo-evolve models --backend codex --json
uv run algo-evolve models --backend openai --api-base http://localhost:8000/v1
```

Reuse saved single-backend or multi-backend ensemble setups stored in
`~/.config/algo-evolve/profiles.yaml` (override location with
`ALGO_EVOLVE_PROFILES_PATH`):

```bash
# List, show, or delete saved profiles
uv run algo-evolve profiles
uv run algo-evolve profiles show my_tiered_ensemble
uv run algo-evolve profiles delete old_profile

# Apply a profile before explicit CLI overrides (--effort accepts default|none|minimal|low|medium|high|xhigh|max|ultra)
uv run algo-evolve run \
  --task examples/circle_packing \
  --profile my_tiered_ensemble \
  --effort high \
  --iterations 15
```

`algo-evolve inspect <run_dir>` also prints a per-arm **Engine performance**
table summarizing `calls`, `accepted`, `errors`, `avg_latency_seconds`,
`mean_reward`, `reward_per_minute`, and `best_score` from recorded trace
latency.

## LLM Backend Configuration

Configure `llm` (single backend) or `llm_ensemble` (multi-backend pool) in your
task's `config.yaml`.

### Antigravity CLI (`agy`)

```yaml
llm:
  backend: agy
  model: gemini-2.5-pro     # optional; effort-variant IDs omit conflicting --effort automatically
  effort: medium            # default | low | medium | high | xhigh | max
  isolate_harness: true     # default: pure-API isolation (sandbox + env strip)
  timeout_seconds: 180      # auto-scaled 120s-300s by effort in configure_task
  use_json_schema: false    # set true to pass --json-schema
  max_retries: 3
```

### Claude Code CLI (`claude`)

```yaml
llm:
  backend: claude
  model: sonnet             # official aliases: default | opus | sonnet | haiku | opusplan
  effort: xhigh             # default | low | medium | high | xhigh | max
  timeout_seconds: 300
  use_json_schema: false
  # Optional custom command_template supporting {prompt}, {model}, {json_schema}:
  # command_template: ["claude", "-p", "{prompt}", "--output-format", "json"]
```

### OpenAI Codex CLI (`codex`)

```yaml
llm:
  backend: codex
  model: gpt-5.3-codex      # discovered live from ~/.codex/models_cache.json
  effort: high              # default | none | minimal | low | medium | high | xhigh | max | ultra
  timeout_seconds: 240
```

### Local OpenAI-Compatible Endpoint (vLLM / Ollama / DGX Spark)

```yaml
llm:
  backend: openai
  api_base: http://localhost:8000/v1
  api_key_env: OPENAI_API_KEY   # optional for local servers
  model: Qwen/Qwen2.5-Coder-32B-Instruct
  timeout_seconds: 180
```

### Multi-Backend Ensemble, ERA Search & Stagnation-Escalating Routing

Mix fast local models with frontier subscription CLIs using four routing
strategies (`evolution.ensemble_strategy` or `--ensemble-strategy`):

- `weighted`: Seeded weighted random selection.
- `ucb1`: Classic UCB1 multi-armed bandit.
- `discounted_ucb`: Non-stationary, cost-aware UCB discounting past rewards by
  `ucb_discount` (default `0.9`) and normalizing mean reward by
  `sqrt(cost_weight)`.
- `tiered`: Stagnation- and failure-escalating router across `fast`, `medium`,
  and `frontier` tiers — starts on `fast`, escalates to `medium` after
  `stagnation_escalation_steps` stagnant steps (or 2 consecutive failures) and
  to `frontier` after `2 * stagnation_escalation_steps` (or 3 consecutive
  failures), plus periodic frontier breakthroughs every `frontier_cadence`
  iterations.

```yaml
research_ideas:
  - "Try multi-start coordinate ascent with adaptive step-size annealing."
  - "Combine spectral initialization with local pairwise swaps."

archive:
  num_islands: 4
  selection_strategy: hybrid    # softmax | puct | hybrid
  puct_c: 1.0
  puct_backprop_on_failure: true

evolution:
  prompt_style: hybrid          # alphaevolve | era_plan_rewrite | hybrid
  ensemble_strategy: tiered     # weighted | ucb1 | discounted_ucb | tiered
  ucb_exploration: 1.4
  ucb_discount: 0.9
  stagnation_escalation_steps: 4
  frontier_cadence: 10
  max_iterations: null          # optional: omit/null for unlimited
  max_wall_time_seconds: 900    # optional: 15m budget
  max_stagnant_iterations: 12   # optional: early stop on plateau

llm_ensemble:
  - name: local_qwen
    backend: openai
    api_base: http://localhost:8000/v1
    model: Qwen/Qwen2.5-Coder-32B-Instruct
    tier: fast
    cost_weight: 0.25
    weight: 0.6
  - name: agy_medium
    backend: agy
    effort: medium
    tier: medium
    cost_weight: 1.0
    weight: 0.25
  - name: agy_frontier
    backend: agy
    effort: high
    tier: frontier
    cost_weight: 3.0
    weight: 0.15
```

## Two-Level Decoupling & Pure-API CLI Isolation

`algo-evolve` cleanly decouples **Agent #1 (outer orchestrator)** from
**Agent #2 (background code mutator)**:

- **Any-on-any (including same-on-same):** Any outer agent (`agy`, `claude`,
  `codex`) can drive `algo-evolve` via CLI or `algo-evolve-mcp` while any
  backend (`agy`, `claude`, `codex`, local `openai`, or a mixed ensemble) —
  including `agy -> agy`, `claude -> claude`, or `codex -> codex` — runs as the
  background mutator.
- **Pure-API isolation (`llm.isolate_harness: true`, default):** Background CLI
  calls are stripped to behave like stateless LLM API requests:
  - **Nested-session env sanitization:** Strips parent-harness session and
    nesting env vars (`CLAUDECODE`, `CLAUDE_CODE_*`, `ANTIGRAVITY_*` while
    preserving auth/app-data paths, `CODEX_THREAD_ID`, `CODEX_SANDBOX*`,
    `CODEX_CI`).
  - **Read-only empty `cwd` & ephemeral config:** Runs inside an empty `0o555`
    directory with an ephemeral `CODEX_HOME` (symlinking auth only) and strict
    flags (`--sandbox`, `--strict-mcp-config`, `--setting-sources ""`,
    `--disable-slash-commands`, `--tools ""`, `-c features.shell_tool=false`,
    `-c project_doc_max_bytes=0`) to block tools, hooks, recursive MCP loading,
    and `CLAUDE.md`/`AGENTS.md` inheritance.
  - **Minimal pure-mutator system prompt:** Replaces the default coding-agent
    system prompt (where supported, or configurable via `llm.system_prompt`)
    with a concise AlphaEvolve/ERA mutator instruction.

### Recommended Effort & Ensemble Tiers

Match reasoning effort (`--effort default|none|minimal|low|medium|high|xhigh|max|ultra`;
`default` uses the model's vendor default) and ensemble weights to your
iteration budget. `configure_task` automatically scales LLM call timeouts by
effort (`120s` for `none`/`minimal`/`low`, `180s` for `medium`/`default`,
`240s` for `high`, `300s` for `xhigh`/`max`/`ultra`) unless overridden:

| Budget | Recommended Mix | Strategy |
|---|---|---|
| **5–30 iterations** | 50% strong (`high`) + 50% frontier (`high`/`xhigh`) | `weighted` / `tiered` |
| **50–150 iterations** | 60% fast (`low`/`medium`) + 25% strong (`high`) + 15% frontier (`high`/`xhigh`) | `tiered` / `discounted_ucb` |
| **150–300+ iterations** | 70% fast (`low`) + 20% strong (`medium`/`high`) + 10% frontier (`high`/`xhigh`) | `discounted_ucb` / `ucb1` |
| **Hybrid local GPU + frontier** | 70% local `openai` (vLLM/Ollama) + 20% CLI strong + 10% CLI frontier | `tiered` / `discounted_ucb` |

## Benchmarks

`algo-evolve` includes a 9-task benchmark suite under
[`benchmarks/`](benchmarks/README.md) spanning geometry (`circle_packing_26`,
`heilbronn_triangle_11`, `max_min_ratio_16`), analysis & combinatorics
(`first_autocorrelation`, `cap_set_8`, `weibull_bin_packing`), black-box
optimization (`multimodal_optimization`), MoE systems load balancing
(`moe_expert_placement`), and GPU kernel optimization
(`triton_fused_rmsnorm_swiglu`). See
[`benchmarks/README.md`](benchmarks/README.md) for baselines, SOTA targets, and
launch commands.

## Authoring a New Task

Create a directory containing three files:

```text
my_task/
  seed_program.py
  evaluator.py
  config.yaml
```

### 1. `seed_program.py`

Wrap the mutable code region in `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`
(or set `evolution.evolve_entire_file: true` to evolve the entire file):

```python
# EVOLVE-BLOCK-START
def solve(problem_input):
    return problem_input


# EVOLVE-BLOCK-END
```

### 2. `evaluator.py`

Implement either a Python function `evaluate(program_path: str) -> dict` (default
`mode: auto` or `mode: function`) or a standalone CLI script (`mode: cli`) that
prints a JSON object to stdout:

```python
def evaluate(program_path: str) -> dict[str, object]:
    # Load program_path, run benchmarks/verification, and return rich diagnostics.
    return {
        "passed": True,
        "score": 0.942,
        "metrics": {"accuracy": 0.942, "latency_ms": 12.3},
        "features": {"complexity": 4.0},
        "diagnostics": "All checks passed; worst-case residual 0.018 on batch 3.",
        "error": None,
    }
```

DeepMind-style `{"scores_to_maximize": {"sum_of_radii": 2.05}}` return dicts are
also accepted automatically.

### 3. `config.yaml` (with Multi-GPU Workers)

Point `evaluator.python_bin` at your project's CUDA/PyTorch/JAX virtualenv and
map `worker_envs` to assign one GPU per concurrent worker:

```yaml
name: custom_gpu_kernel
problem_description: |
  Optimize the fused PyTorch/Triton kernel in `seed_program.py` for throughput
  while matching fp32 reference outputs within 1e-4.
seed_program_path: seed_program.py

llm:
  backend: agy
  effort: high

archive:
  selection_strategy: hybrid
  puct_c: 1.0

evaluator:
  evaluator_path: evaluator.py
  mode: function
  python_bin: /path/to/cuda-venv/bin/python
  timeout_seconds: 120.0
  env:
    PYTHONHASHSEED: "0"
  worker_envs:
    - CUDA_VISIBLE_DEVICES: "0"
    - CUDA_VISIBLE_DEVICES: "1"

evolution:
  prompt_style: hybrid
  max_iterations: 40
  max_workers: 2
  seed: 42
```

## Agent Integration (`algo-evolve` MCP Server & Skill)

`algo-evolve` ships with a dual-mode MCP server (`algo-evolve-mcp`, alias
`local-alphaevolve-mcp`) and a harness-agnostic agent skill
([`skills/algo-evolve/SKILL.md`](skills/algo-evolve/SKILL.md)) so coding agents
(Google Antigravity, Claude Code, OpenAI Codex CLI) can scaffold, validate,
configure, run, inspect, resume, and audit evolutionary tasks directly.

> **Note:** Coding-agent CLIs (`agy`, `claude`, `codex`) are **strictly
> user-installed prerequisites** and are never bundled, downloaded, or installed
> by `algo-evolve`, `local-alphaevolve`, or `scripts/install.sh`.

### Automated Setup (`scripts/install.sh`)

Run `bash scripts/install.sh` (or see [`INSTALL.md`](INSTALL.md)) to install the
package with `[mcp]`, symlink `skills/algo-evolve`, and register the
`algo-evolve` MCP server across detected harnesses:

| Harness | Skill Symlink | MCP Config |
|---|---|---|
| **Google Antigravity** | `~/.gemini/config/skills/algo-evolve` | `~/.gemini/config/mcp_config.json` (`mcpServers.algo-evolve`) |
| **Claude Code** | `~/.claude/skills/algo-evolve` | `~/.claude.json` (`mcpServers.algo-evolve`) |
| **OpenAI Codex CLI** | `~/.agents/skills/algo-evolve` | `~/.codex/config.toml` (`[mcp_servers.algo-evolve]`) |

### MCP Tools & CLI JSON Fallback

The `algo-evolve` MCP server exposes 12 tools: `ping`, `list_backends`,
`list_models`, `manage_profiles`, `scaffold_task`, `validate_task`,
`get_launch_questionnaire`, `configure_task`, `run_evolution`,
`resume_evolution`, `inspect_run`, and `get_best_program`. All 12 tools also
work in zero-dependency CLI JSON mode without installing `[mcp]`:

```bash
algo-evolve-mcp list
algo-evolve-mcp call ping '{}'
algo-evolve-mcp call list_models '{}'
algo-evolve-mcp call get_launch_questionnaire '{"task_dir": "examples/bin_packing", "round_number": 1}'
```

### Dynamic 3-Round Interactive Pre-Launch Handover

When driven through [`skills/algo-evolve/SKILL.md`](skills/algo-evolve/SKILL.md)
(or via MCP), coding agents run an agent-agnostic 3-round pre-launch handover
right after `validate_task` passes:

1. Call `get_launch_questionnaire(task_dir, seed_runtime_seconds=..., round_number=...)`
   backed by live `list_models` discovery and saved profiles in
   `~/.config/algo-evolve/profiles.yaml`:
   - **Round 1 (`backend_profile`):** Backend / cross-CLI ensemble (or apply a
     saved profile), routing strategy (`tiered`, `discounted_ucb`, or
     single-backend), and isolation / schema mode.
   - **Round 2 (`model_effort`):** Live discovered model & reasoning-effort
     picker populated from `list_models` (showing vendor defaults, effort-scaled
     timeouts `120s`–`300s`, and concrete `fast`/`medium`/`frontier` ensemble
     role mappings), plus optional profile saving.
   - **Round 3 (`budget_search`):** Stopping budget (iteration / wall-time /
     open-ended), search & concurrency preset (`Hybrid Islands + ERA PUCT`,
     `ERA Tree Search (PUCT + Recombination)`, Island, Parallel, MAP-Elites, or
     Greedy), and early-stop guardrails (`max_stagnant_iterations` /
     `target_score`).
2. Render each round using the active harness's native multiple-choice prompt
   (`ask_question` in Antigravity, `AskUserQuestion` in Claude Code,
   `request_user_input` in Codex, or a numbered markdown fallback).
3. Apply choices (plus `profile`, `save_as_profile`, `research_ideas`,
   `selection_strategy`, and `prompt_style`) atomically to `config.yaml` via
   `configure_task(...)` before launching `run_evolution`.
4. Inspect progress and per-arm latency / `reward_per_minute` telemetry via
   `inspect_run` (`engine_performance`) and `get_best_program`.

### Manual MCP & Skill Registration

If you prefer registering manually instead of running `scripts/install.sh`:

- **Google Antigravity** (`~/.gemini/config/mcp_config.json`):
  ```json
  {
    "mcpServers": {
      "algo-evolve": {
        "command": "algo-evolve-mcp",
        "args": []
      }
    }
  }
  ```
- **Claude Code**:
  ```bash
  claude mcp add --scope user algo-evolve -- algo-evolve-mcp
  ```
- **OpenAI Codex CLI** (`~/.codex/config.toml`):
  ```toml
  [mcp_servers.algo-evolve]
  command = "algo-evolve-mcp"
  args = []
  ```
- **Skill symlinks**:
  ```bash
  # Google Antigravity
  ln -s /path/to/we-have-alphaevolve-at-home/skills/algo-evolve ~/.gemini/config/skills/algo-evolve

  # Claude Code
  ln -s /path/to/we-have-alphaevolve-at-home/skills/algo-evolve ~/.claude/skills/algo-evolve

  # OpenAI Codex CLI
  ln -s /path/to/we-have-alphaevolve-at-home/skills/algo-evolve ~/.agents/skills/algo-evolve
  ```

## Run Directory Layout

Every run writes self-contained artifacts under `--output <run_dir>`:

- `task_config.json`: Resolved task configuration snapshot.
- `checkpoint.json`: Atomic checkpoint (archive + PUCT visit counts, RNG states,
  engine state, sibling outcomes, tried research-idea count, stats).
- `best_program.py`: Best valid program discovered so far.
- `trace.jsonl`: Append-only record of every iteration, status, diff, and score.
- `llm_calls/`: Per-iteration prompt and raw LLM response logs.

## Changelog

See [`CHANGELOG.md`](CHANGELOG.md) for release history.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
