# We Have AlphaEvolve At Home (`local-alphaevolve`)

A lightweight, local-first, CLI-native evolutionary coding harness inspired by
Google DeepMind's
[AlphaEvolve](https://arxiv.org/abs/2506.13131)
(`google-deepmind/alphaevolve`, Apache 2.0).

## Design & Attribution

`local-alphaevolve` is a clean, superset re-implementation built to run
evolutionary discovery on local workstations and GPU nodes without Docker or
paid per-token cloud API keys:

- **Drop-in task & diff compatibility:** Preserves DeepMind's
  `# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` markers, `SEARCH/REPLACE`
  diff blocks, and `scores_to_maximize` evaluator return dictionaries (plus full
  block replacement and structured JSON output).
- **CLI-first LLM mutators:** Invokes local subscription coding-agent CLIs
  (`agy`, `claude`, `codex`) in read-only isolated temporary working directories
  with process-group timeouts and exponential backoff on rate limits, alongside
  local OpenAI-compatible HTTP servers (`vLLM`, `Ollama`, DGX Spark) and
  weighted/UCB1 multi-backend ensembles.
- **GPU-ready subprocess evaluation:** Replaces Docker with isolated
  subprocesses supporting custom `python_bin` interpreters, strict process-group
  wall-clock timeouts, crash/OOM isolation, and per-worker environment variables
  (e.g. `CUDA_VISIBLE_DEVICES`).
- **Exact checkpoint & resume:** Atomic `checkpoint.json` snapshots archive
  populations, MAP-Elites cells, RNG state, prompt sampler RNG state, and engine
  state so interrupted runs resume bit-for-bit identically.

Attribution: The evolutionary paradigm, `# EVOLVE-BLOCK` markers, and
`examples/circle_packing` seed/evaluator structure are adapted from Google
DeepMind's `alphaevolve` (Copyright 2026 Google LLC, Apache License 2.0).

## Quickstart

### Prerequisites (Optional User-Installed Coding CLIs)

`local-alphaevolve` runs offline out of the box using `--backend mock` or
against any local OpenAI-compatible HTTP endpoint (`vLLM`, `Ollama`, etc.).

If you use a CLI backend (`agy`, `claude`, or `codex`), that CLI is a
**strictly user-installed prerequisite** — `local-alphaevolve` never bundles,
downloads, or installs coding-agent CLIs on your behalf. Install and
authenticate your preferred CLI separately before selecting it:

- `agy` (Antigravity CLI)
- `claude` (Claude Code CLI)
- `codex` (OpenAI Codex CLI)

### 1. Install with `uv`

```bash
uv sync --dev
```

### 2. Run an offline smoke test (`--backend mock`)

```bash
uv run local-alphaevolve run \
  --task examples/bin_packing \
  --output runs/bin_packing_mock \
  --backend mock \
  --iterations 4
```

Inspect the run summary and best program path:

```bash
uv run local-alphaevolve inspect runs/bin_packing_mock
```

### 3. Flexible Budgets & Graceful Resume

Stop evolution by iteration count, wall-clock time, target score, stagnation
patience, or `Ctrl-C` (`SIGINT`/`SIGTERM`), then resume from the exact atomic
checkpoint:

```bash
# Run without a fixed iteration cap, stopping on 15m wall time, target score,
# or 10 stagnant iterations (Ctrl-C finishes the active step and checkpoints)
uv run local-alphaevolve run \
  --task examples/circle_packing \
  --output runs/circle_packing_flex \
  --backend agy \
  --unlimited \
  --max-time 15m \
  --target-score 2.05 \
  --max-stagnant 10

# Continue an existing run with extra iterations (exact RNG & archive state)
uv run local-alphaevolve run \
  --resume runs/bin_packing_mock \
  --extra-iterations 4
```

You can also pass `--iterations <total>` to extend the total iteration budget,
or override `--max-time` (supports plain seconds or `s`/`m`/`h`/`d` suffixes),
`--target-score`, `--max-stagnant`, and `--ensemble-strategy` on `--resume`.

### 4. Run live with `agy` (default backend)

```bash
uv run local-alphaevolve run \
  --task examples/bin_packing \
  --output runs/bin_packing_agy \
  --backend agy \
  --effort medium \
  --iterations 10
```

Or run the circle packing example (`n=16` circles in a unit square):

```bash
uv run local-alphaevolve run \
  --task examples/circle_packing \
  --output runs/circle_packing_agy \
  --backend agy \
  --iterations 15
```

## LLM Backend Configuration

Configure `llm` (single backend) or `llm_ensemble` (multi-backend pool) in your
task's `config.yaml`.

### Antigravity CLI (`agy`)

```yaml
llm:
  backend: agy
  model: gemini-2.5-pro     # optional
  effort: medium            # minimal | low | medium | high | xhigh | max
  isolate_harness: true     # default: pure-API isolation (sandbox + env strip)
  timeout_seconds: 120
  use_json_schema: false    # set true to pass --json-schema
  max_retries: 3
```

### Claude Code CLI (`claude`)

```yaml
llm:
  backend: claude
  model: claude-sonnet-4-5  # optional
  timeout_seconds: 120
  use_json_schema: false
  # Optional custom command_template supporting {prompt}, {model}, {json_schema}:
  # command_template: ["claude", "-p", "{prompt}", "--output-format", "json"]
```

### OpenAI Codex CLI (`codex`)

```yaml
llm:
  backend: codex
  model: o4-mini            # optional
  timeout_seconds: 120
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

### Multi-Backend Ensemble, Cost-Aware UCB & Stagnation-Escalating Routing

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
evolution:
  ensemble_strategy: tiered   # weighted | ucb1 | discounted_ucb | tiered
  ucb_exploration: 1.4
  ucb_discount: 0.9
  stagnation_escalation_steps: 4
  frontier_cadence: 10
  max_iterations: null        # optional: omit/null for unlimited
  max_wall_time_seconds: 900  # optional: 15m budget
  max_stagnant_iterations: 12 # optional: early stop on plateau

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

`local-alphaevolve` cleanly decouples **Agent #1 (outer orchestrator)** from
**Agent #2 (background code mutator)**:

- **Any-on-any (including same-on-same):** Any outer agent (`agy`, `claude`,
  `codex`) can drive `local-alphaevolve` via CLI or `local-alphaevolve-mcp`
  while any backend (`agy`, `claude`, `codex`, local `openai`, or a mixed
  ensemble) — including `agy -> agy`, `claude -> claude`, or `codex -> codex` —
  runs as the background mutator.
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
    with a concise AlphaEvolve-style diff mutator instruction.

### Recommended Effort & Ensemble Tiers

Match reasoning effort (`--effort minimal|low|medium|high|xhigh|max`) and
ensemble weights to your iteration budget (mirroring AlphaEvolve's
fast/strong/frontier mix):

| Budget | Recommended Mix | Strategy |
|---|---|---|
| **5–30 iterations** | 50% strong (`high`) + 50% frontier (`high`/`xhigh`) | `weighted` |
| **50–150 iterations** | 60% fast (`low`/`medium`) + 25% strong (`high`) + 15% frontier (`high`/`xhigh`) | `weighted` / `ucb1` |
| **150–300+ iterations** | 70% fast (`low`) + 20% strong (`medium`/`high`) + 10% frontier (`high`/`xhigh`) | `ucb1` |
| **Hybrid local GPU + frontier** | 70% local `openai` (vLLM/Ollama) + 20% CLI strong + 10% CLI frontier | `ucb1` |

## Benchmarks

`local-alphaevolve` includes a 9-task benchmark suite under
[`benchmarks/`](benchmarks/README.md) spanning geometry (`circle_packing_26`,
`heilbronn_triangle_11`, `max_min_ratio_16`), analysis & combinatorics
(`first_autocorrelation`, `cap_set_8`, `weibull_bin_packing`), black-box
optimization (`multimodal_optimization`), MoE systems load balancing
(`moe_expert_placement`), and GPU kernel optimization
(`triton_fused_rmsnorm_swiglu`). See
[benchmarks/README.md](benchmarks/README.md) for baselines, SOTA targets, and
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
  max_iterations: 40
  max_workers: 2
  seed: 42
```

## Agent Integration (MCP Server & Skill)

`local-alphaevolve` ships with a dual-mode MCP server (`local-alphaevolve-mcp`)
and a harness-agnostic agent skill (`skills/local-alphaevolve/SKILL.md`) so
coding agents (Google Antigravity, Claude Code, OpenAI Codex CLI) can scaffold,
validate, run, inspect, and resume evolutionary tasks directly.

> **Note:** Coding-agent CLIs (`agy`, `claude`, `codex`) remain strictly
> user-installed prerequisites and are never bundled, downloaded, or installed
> by `local-alphaevolve`.

### Install with the Optional `[mcp]` Extra

```bash
# Install both `local-alphaevolve` and `local-alphaevolve-mcp` from GitHub
uv tool install "git+https://github.com/biprateep/we-have-alphaevolve-at-home.git[mcp]"

# Or from a local clone
uv tool install --editable ".[mcp]"
```

The MCP server exposes 10 tools: `ping`, `list_backends`, `scaffold_task`,
`validate_task`, `get_launch_questionnaire`, `configure_task`,
`run_evolution`, `resume_evolution`, `inspect_run`, and `get_best_program`.
All 10 tools also work in zero-dependency CLI JSON mode without installing
`[mcp]`:

```bash
local-alphaevolve-mcp list
local-alphaevolve-mcp call ping '{}'
local-alphaevolve-mcp call get_launch_questionnaire '{"task_dir": "examples/bin_packing"}'
```

### Two-Round Interactive Pre-Launch Handover

When driven through `skills/local-alphaevolve/SKILL.md` (or via MCP), coding
agents run an agent-agnostic two-round pre-launch handover right after
`validate_task` passes:

1. Call `get_launch_questionnaire(task_dir, seed_runtime_seconds=...)` to build
   two tailored 3-question rounds based on detected installed CLIs (`agy`,
   `claude`, `codex`) and seed runtime:
   - **Round 1 (`backend_routing`):** Backend / cross-CLI ensemble,
     routing & effort tier (`tiered`, `discounted_ucb`, or single-backend), and
     isolation / schema mode.
   - **Round 2 (`budget_search`):** Stopping budget (iteration / wall-time /
     open-ended), island & worker concurrency, and early-stop guardrails
     (`max_stagnant_iterations` / `target_score`).
2. Render each round using the active harness's native multiple-choice prompt
   with the tailored `(Recommended)` choice first:
   - **Google Antigravity:** `ask_question`
   - **Claude Code:** `AskUserQuestion`
   - **OpenAI Codex CLI:** `request_user_input`
   - **Fallback (any harness):** numbered markdown list
3. Apply choices (plus any custom overrides) atomically to `config.yaml` via
   `configure_task(task_dir, selections=..., overrides=...)` before launching
   `run_evolution`.

### Register the MCP Server

- **Google Antigravity** (`~/.gemini/config/mcp_config.json`):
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

### Install the Agent Skill

Symlink or copy `skills/local-alphaevolve` into your agent's skills directory
(see [skills/local-alphaevolve/SKILL.md](skills/local-alphaevolve/SKILL.md)):

```bash
# Google Antigravity
ln -s /path/to/local-alphaevolve/skills/local-alphaevolve ~/.gemini/config/skills/local-alphaevolve

# Claude Code
ln -s /path/to/local-alphaevolve/skills/local-alphaevolve ~/.claude/skills/local-alphaevolve

# OpenAI Codex CLI
ln -s /path/to/local-alphaevolve/skills/local-alphaevolve ~/.codex/skills/local-alphaevolve
```

## Run Directory Layout

Every run writes self-contained artifacts under `--output <run_dir>`:

- `task_config.json`: Resolved task configuration snapshot.
- `checkpoint.json`: Atomic checkpoint (archive, RNG states, engine state, stats).
- `best_program.py`: Best valid program discovered so far.
- `trace.jsonl`: Append-only record of every iteration, status, diff, and score.
- `llm_calls/`: Per-iteration prompt and raw LLM response logs.

## License

Apache License 2.0. See [LICENSE](LICENSE).
