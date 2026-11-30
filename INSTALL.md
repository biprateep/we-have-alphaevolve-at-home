# Installation & Release Guide

`local-alphaevolve` (CLI aliases: `algo-evolve` / `local-alphaevolve`, MCP
server & skill name: **`algo-evolve`**) installs cleanly via `uv` and pairs
with Google Antigravity, Claude Code, and OpenAI Codex.

---

## Prerequisites: User-Installed Coding-Agent CLIs

`local-alphaevolve` **never bundles, downloads, installs, or modifies**
coding-agent CLIs (`agy`, `claude`, `codex`). Install and authenticate
whichever CLI(s) you plan to use separately through their official installers,
or point `llm.backend: openai` at a local OpenAI-compatible server (`vLLM`,
`Ollama`).

You also need:
- Python `>= 3.11`
- [uv](https://docs.astral.sh/uv/) (recommended for fast isolated tool installs)

---

## Option 1 — Clone + One-Command Installer (Recommended for Skill + MCP)

Clone the repository and run the idempotent, ownership-checked installer:

```bash
git clone https://github.com/biprateep/we-have-alphaevolve-at-home.git
cd we-have-alphaevolve-at-home

# Preview every planned change without touching disk:
bash scripts/install.sh --dry-run

# Install editable package + [mcp] extra, link skills/algo-evolve, and register MCP:
bash scripts/install.sh
```

### Installer Flags

- `--harness agy|claude|codex|all` — target one harness or all detected
  harnesses (default: `all`).
- `--with-mcp` / `--skip-mcp` — register the `algo-evolve` MCP server (default:
  `--with-mcp`) or link only the skill.
- `--dry-run` — print all planned links and config edits without writing
  anything.
- `--uninstall` — cleanly remove only symlinks and MCP entries owned by this
  installer (leaves unrelated user skills, MCP servers, and this clone intact).

### Harness Targets & Environment Overrides

| Harness | Skill Symlink | MCP Config | Env Override(s) |
|---|---|---|---|
| **Google Antigravity** | `~/.gemini/config/skills/algo-evolve` | `~/.gemini/config/mcp_config.json` (`mcpServers.algo-evolve`) | `GEMINI_CONFIG_DIR` |
| **Claude Code** | `~/.claude/skills/algo-evolve` | `~/.claude.json` (`mcpServers.algo-evolve`) | `CLAUDE_CONFIG_DIR` |
| **OpenAI Codex** | `~/.agents/skills/algo-evolve` | `~/.codex/config.toml` (`[mcp_servers.algo-evolve]`) | `CODEX_HOME`, `AGENTS_SKILLS_DIR` |

Skills are symlinked directly to the cloned repository, so `git pull` publishes
`SKILL.md` updates immediately. Newly registered MCP servers and
Antigravity/Codex skills load at the **next session start**.

---

## Option 2 — Zero-Clone CLI + MCP Install (`uv tool install`)

If you only want the CLI and MCP server binaries without cloning the repo:

```bash
# Latest main:
uv tool install "git+https://github.com/biprateep/we-have-alphaevolve-at-home.git[mcp]"

# Or pinned to a tagged release:
uv tool install "git+https://github.com/biprateep/we-have-alphaevolve-at-home.git@v0.3.0[mcp]"
```

Verify both entry points:

```bash
algo-evolve --help
algo-evolve models
algo-evolve-mcp call ping '{}'
```

(Legacy `local-alphaevolve` and `local-alphaevolve-mcp` commands remain
installed as backward-compatible aliases.)

---

## Reusable Backend & Ensemble Profiles

`algo-evolve` stores reusable single-backend and multi-CLI ensemble presets in
`~/.config/algo-evolve/profiles.yaml` (override the path with
`ALGO_EVOLVE_PROFILES_PATH`).

- **Discover live vendor models & efforts:** `algo-evolve models [--backend agy|claude|codex|openai] [--api-base URL] [--json]`
- **Inspect or delete saved profiles:** `algo-evolve profiles [list | show <name> | delete <name>]`
- **Launch with a saved profile:** `algo-evolve run --task path/to/task --profile <name>` (explicit `--backend`, `--model`, or `--effort` flags override the profile)
- **Save from interactive handover:** Pass `save_as_profile="<name>"` to `configure_task` (or manage directly via the `manage_profiles` MCP tool).

---

## Codex Sandbox Note (`uv` Cache)

OpenAI Codex runs shell commands in a sandbox without write access outside the
workspace. Native MCP tools run outside that sandbox and work directly; if
you also run `uv` commands inside Codex's shell, you can allow `uv`'s cache
directories in `~/.codex/config.toml`:

```toml
[sandbox_workspace_write]
writable_roots = ["/path/to/your/.cache/uv", "/path/to/your/.local/share/uv"]
```

---

## GPU Evaluator Setup (PyTorch / Triton / CUDA)

Core `local-alphaevolve` intentionally depends only on `numpy` and `pyyaml`.
For GPU benchmarks (such as `benchmarks/triton_fused_rmsnorm_swiglu`) or your
own CUDA evaluators, point `evaluator.python_bin` in your task's `config.yaml`
at your dedicated GPU Python environment and pin GPUs via `worker_envs`:

```yaml
evaluator:
  evaluator_path: evaluator.py
  mode: auto
  python_bin: /path/to/your/gpu-venv/bin/python
  timeout_seconds: 120.0
  worker_envs:
    - CUDA_VISIBLE_DEVICES: "0"
```

---

## Cutting a Release (Maintainers)

From a clean, up-to-date `main` branch with matching versions in
`pyproject.toml`, `src/local_alphaevolve/__init__.py`, and
`skills/algo-evolve/SKILL.md`:

```bash
bash scripts/release.sh v0.3.0
```

Pushing the annotated `v*` tag triggers `.github/workflows/release.yml` to
create the GitHub Release with auto-generated notes.
