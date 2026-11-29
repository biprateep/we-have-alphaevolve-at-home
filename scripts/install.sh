#!/usr/bin/env bash
# ==============================================================================
# algo-evolve (we-have-alphaevolve-at-home) installer — safe & idempotent.
#
#   bash scripts/install.sh                        # install CLI+MCP + skills
#   bash scripts/install.sh --dry-run              # preview all changes safely
#   bash scripts/install.sh --harness agy          # target Antigravity only
#   bash scripts/install.sh --harness claude --harness codex
#   bash scripts/install.sh --skip-mcp             # skills + CLI only (no MCP)
#   bash scripts/install.sh --with-mcp             # include MCP setup (default)
#   bash scripts/install.sh --uninstall            # remove owned links & MCPs
#
# HARD SAFETY GUARANTEES:
#   - NEVER installs, downloads, upgrades, or touches `agy`, `claude`, or
#     `codex` binaries. Coding-agent CLIs are strictly user-installed.
#   - Only updates owned skill symlinks and owned `algo-evolve` MCP entries
#     using locked, atomic writes. Unrelated skills and MCP servers are never
#     overwritten or removed.
#
# Harness targets (override via env vars):
#   Antigravity : ${GEMINI_CONFIG_DIR:-~/.gemini/config}/skills/algo-evolve
#                 ${GEMINI_CONFIG_DIR:-~/.gemini/config}/mcp_config.json
#   Claude Code : ${CLAUDE_CONFIG_DIR:-~/.claude}/skills/algo-evolve
#                 ${CLAUDE_CONFIG_DIR:+${CLAUDE_CONFIG_DIR}/.claude.json}
#                   (or ~/.claude.json when CLAUDE_CONFIG_DIR is unset)
#   OpenAI Codex: ${AGENTS_SKILLS_DIR:-~/.agents/skills}/algo-evolve
#                 ${CODEX_HOME:-~/.codex}/config.toml
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKILL_NAME="algo-evolve"
MCP_NAME="algo-evolve"
SKILL_SRC="$REPO_ROOT/skills/$SKILL_NAME"
CONFIG_HELPER="$REPO_ROOT/scripts/install_config.py"

AG_DIR="${GEMINI_CONFIG_DIR:-$HOME/.gemini/config}"
CLAUDE_DIR="${CLAUDE_CONFIG_DIR:-$HOME/.claude}"
if [ -n "${CLAUDE_CONFIG_DIR:-}" ]; then
    CLAUDE_MCP_CFG="$CLAUDE_CONFIG_DIR/.claude.json"
else
    CLAUDE_MCP_CFG="$HOME/.claude.json"
fi
CODEX_DIR="${CODEX_HOME:-$HOME/.codex}"
AGENTS_DIR="${AGENTS_SKILLS_DIR:-$HOME/.agents/skills}"

MODE="install"
DRY_RUN=0
WITH_MCP=1
HARNESSES=()

while [ "$#" -gt 0 ]; do
    arg="$1"
    shift
    case "$arg" in
        --uninstall) MODE="uninstall" ;;
        --dry-run)   DRY_RUN=1 ;;
        --with-mcp)  WITH_MCP=1 ;;
        --skip-mcp)  WITH_MCP=0 ;;
        --harness)
            if [ "$#" -eq 0 ] || [ -z "$1" ]; then
                echo "error: --harness requires agy|claude|codex|all" >&2
                exit 1
            fi
            HARNESSES+=("$1")
            shift ;;
        --harness=*)
            HARNESSES+=("${arg#--harness=}") ;;
        -h|--help)
            sed -n '2,/^set -euo pipefail$/p' "${BASH_SOURCE[0]}" \
                | sed '$d' | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *)
            echo "error: unknown option '$arg' (try --help)" >&2
            exit 1 ;;
    esac
done

WANT_AGY=0
WANT_CLAUDE=0
WANT_CODEX=0
EXPLICIT_HARNESS=0
if [ "${#HARNESSES[@]}" -eq 0 ]; then
    WANT_AGY=1
    WANT_CLAUDE=1
    WANT_CODEX=1
else
    EXPLICIT_HARNESS=1
    for h in "${HARNESSES[@]}"; do
        case "$h" in
            agy|antigravity) WANT_AGY=1 ;;
            claude)          WANT_CLAUDE=1 ;;
            codex)           WANT_CODEX=1 ;;
            all)             WANT_AGY=1; WANT_CLAUDE=1; WANT_CODEX=1 ;;
            *)
                echo "error: unknown harness '$h' (expected agy|claude|codex|all)" >&2
                exit 1 ;;
        esac
    done
fi

echo "== algo-evolve $MODE =="
echo "  repo: $REPO_ROOT"

# --- Step 1: Check Python >= 3.11 and uv (never install coding-agent CLIs) ----
PYTHON_BIN=""
if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
else
    echo "error: python3 >= 3.11 is required." >&2
    exit 1
fi

if ! "$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    echo "error: Python >= 3.11 is required (found $("$PYTHON_BIN" --version 2>&1))." >&2
    exit 1
fi

HAS_UV=0
if command -v uv >/dev/null 2>&1; then
    HAS_UV=1
fi

# --- Step 2: Sync package environment (install mode only) ---------------------
MCP_CMD="$REPO_ROOT/.venv/bin/algo-evolve-mcp"
if [ "$MODE" = "install" ]; then
    if [ "$DRY_RUN" = 1 ]; then
        if [ "$WITH_MCP" = 1 ]; then
            echo "  [dry-run] uv sync --extra mcp (in $REPO_ROOT)"
            echo "  [dry-run] smoke-test: $MCP_CMD call ping '{}'"
        else
            echo "  [dry-run] uv sync (in $REPO_ROOT)"
        fi
    else
        if [ "$HAS_UV" = 0 ]; then
            echo "error: uv is required for installation. Install uv from https://docs.astral.sh/uv/" >&2
            exit 1
        fi
        if [ "$WITH_MCP" = 1 ]; then
            (cd "$REPO_ROOT" && uv sync --extra mcp)
        else
            (cd "$REPO_ROOT" && uv sync)
        fi
        PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
        if [ "$WITH_MCP" = 1 ]; then
            if "$MCP_CMD" call ping '{}' >/dev/null 2>&1; then
                echo "  smoke: algo-evolve-mcp responds (CLI JSON mode)"
            else
                echo "error: algo-evolve-mcp smoke test failed; aborting registration." >&2
                "$MCP_CMD" call ping '{}' || true
                exit 1
            fi
        fi
    fi
fi

# --- Step 3: Link skill & register MCP per selected/detected harness ----------
HELPER_FLAGS=()
[ "$DRY_RUN" = 1 ] && HELPER_FLAGS+=(--dry-run)
FAILED=0

configure_harness() {
    local label="$1" client="$2" skill_target="$3" mcp_cfg="$4"
    echo ""
    echo "-- $label"
    if ! "$PYTHON_BIN" "$CONFIG_HELPER" links \
            --source "$SKILL_SRC" --target "$skill_target" \
            --skill "$SKILL_NAME" --mode "$MODE" \
            ${HELPER_FLAGS+"${HELPER_FLAGS[@]}"}; then
        FAILED=1
    fi
    if [ "$WITH_MCP" = 1 ]; then
        if ! "$PYTHON_BIN" "$CONFIG_HELPER" mcp \
                --client "$client" --config "$mcp_cfg" \
                --name "$MCP_NAME" --command "$MCP_CMD" \
                --mode "$MODE" \
                ${HELPER_FLAGS+"${HELPER_FLAGS[@]}"}; then
            FAILED=1
        fi
    fi
}

if [ "$WANT_AGY" = 1 ]; then
    if [ "$EXPLICIT_HARNESS" = 1 ] || [ -d "$AG_DIR" ] \
            || [ -d "$HOME/.gemini" ] || command -v agy >/dev/null 2>&1; then
        configure_harness "Google Antigravity" "antigravity" \
            "$AG_DIR/skills" "$AG_DIR/mcp_config.json"
    else
        echo ""
        echo "-- Google Antigravity (not detected — skipped)"
    fi
fi

if [ "$WANT_CLAUDE" = 1 ]; then
    if [ "$EXPLICIT_HARNESS" = 1 ] || [ -d "$CLAUDE_DIR" ] \
            || [ -f "$CLAUDE_MCP_CFG" ] || command -v claude >/dev/null 2>&1; then
        configure_harness "Claude Code" "claude" \
            "$CLAUDE_DIR/skills" "$CLAUDE_MCP_CFG"
    else
        echo ""
        echo "-- Claude Code (not detected — skipped)"
    fi
fi

if [ "$WANT_CODEX" = 1 ]; then
    if [ "$EXPLICIT_HARNESS" = 1 ] || [ -d "$CODEX_DIR" ] \
            || [ -d "$AGENTS_DIR" ] || command -v codex >/dev/null 2>&1; then
        configure_harness "OpenAI Codex" "codex" \
            "$AGENTS_DIR" "$CODEX_DIR/config.toml"
    else
        echo ""
        echo "-- OpenAI Codex (not detected — skipped)"
    fi
fi

# --- Step 4: Report detected coding-agent CLIs (read-only) --------------------
echo ""
echo "-- Detected coding-agent CLIs (user-installed prerequisites)"
for cli_name in agy claude codex; do
    if command -v "$cli_name" >/dev/null 2>&1; then
        echo "  $cli_name: found ($(command -v "$cli_name"))"
    else
        echo "  $cli_name: not found (install separately if you want to use it)"
    fi
done

if [ "$FAILED" = 1 ]; then
    echo "" >&2
    echo "One or more harness updates failed (see errors above)." >&2
    exit 1
fi

echo ""
if [ "$DRY_RUN" = 1 ]; then
    echo "Dry run complete — no files were modified."
elif [ "$MODE" = "uninstall" ]; then
    echo "Uninstall complete. Restart your agent harness to drop removed tools/skills."
else
    echo "Install complete. Start a new agent session to load MCP tools and skills."
    echo "CLI JSON mode works immediately: $MCP_CMD call ping '{}'"
fi
