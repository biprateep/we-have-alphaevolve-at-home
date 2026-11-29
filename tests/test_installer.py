# Copyright 2026 local-alphaevolve contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for ``scripts/install_config.py`` ownership-aware updates."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import tomllib
from typing import Any

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_HELPER_PATH = _REPO_ROOT / "scripts" / "install_config.py"


def _load_install_config() -> Any:
    """Loads ``scripts/install_config.py`` cleanly without sys.path edits."""
    spec = importlib.util.spec_from_file_location(
        "lae_install_config", _HELPER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_fake_skill(
    base_dir: pathlib.Path,
    name: str = "algo-evolve",
) -> pathlib.Path:
    """Creates a minimal valid skill folder containing ``SKILL.md``."""
    skill_dir = base_dir / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: algo-evolve\n---\n", encoding="utf-8"
    )
    return skill_dir


def test_skill_link_dry_run_install_and_idempotency(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies dry-run, initial install, and idempotent re-install."""
    helper = _load_install_config()
    source = _make_fake_skill(tmp_path)
    target = tmp_path / "harness_skills"

    dry = helper.update_skill_link(
        source_dir=source,
        target_dir=target,
        skill_name="algo-evolve",
        mode="install",
        dry_run=True,
    )
    assert dry["dry_run"] is True and dry["changed"] is True
    assert not target.exists()

    first = helper.update_skill_link(
        source_dir=source,
        target_dir=target,
        skill_name="algo-evolve",
        mode="install",
    )
    link_path = target / "algo-evolve"
    assert first["changed"] is True
    assert link_path.is_symlink() and link_path.resolve() == source.resolve()

    second = helper.update_skill_link(
        source_dir=source,
        target_dir=target,
        skill_name="algo-evolve",
        mode="install",
    )
    assert second["changed"] is False


def test_skill_link_uninstall_removes_owned_link_and_receipt(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies uninstall removes only owned symlinks and receipt state."""
    helper = _load_install_config()
    source = _make_fake_skill(tmp_path)
    target = tmp_path / "uninstall_skills"
    helper.update_skill_link(
        source_dir=source,
        target_dir=target,
        skill_name="algo-evolve",
        mode="install",
    )
    removed = helper.update_skill_link(
        source_dir=source,
        target_dir=target,
        skill_name="algo-evolve",
        mode="uninstall",
    )
    link_path = target / "algo-evolve"
    assert removed["changed"] is True
    assert not link_path.exists() and not link_path.is_symlink()
    assert not (target / ".algo-evolve-links.json").exists()


def test_skill_link_protects_unowned_user_paths(tmp_path: pathlib.Path) -> None:
    """Refuses to overwrite or delete unowned user directories or symlinks."""
    helper = _load_install_config()
    source = _make_fake_skill(tmp_path)
    target = tmp_path / "claude_skills"
    user_dir = target / "algo-evolve"
    user_dir.mkdir(parents=True)
    (user_dir / "custom.txt").write_text("user owned", encoding="utf-8")

    with pytest.raises(ValueError, match="not owned"):
        helper.update_skill_link(
            source_dir=source,
            target_dir=target,
            skill_name="algo-evolve",
            mode="install",
        )
    assert (user_dir / "custom.txt").read_text(encoding="utf-8") == "user owned"


def _seed_json_mcp_config(cfg_path: pathlib.Path) -> None:
    """Writes a sample JSON MCP config containing an unrelated server."""
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "other-tool": {"command": "other-bin", "args": ["--flag"]}
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def test_json_mcp_registration_preserves_unrelated_servers(
    tmp_path: pathlib.Path,
) -> None:
    """Updates JSON MCP configs atomically while keeping third-party servers."""
    helper = _load_install_config()
    cfg_path = tmp_path / "mcp_config.json"
    _seed_json_mcp_config(cfg_path)

    helper.update_mcp_registration(
        client="antigravity",
        config_path=cfg_path,
        name="algo-evolve",
        command="algo-evolve-mcp",
        mode="install",
    )
    installed = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert installed["mcpServers"]["other-tool"]["command"] == "other-bin"
    assert installed["mcpServers"]["algo-evolve"] == {
        "command": "algo-evolve-mcp",
        "args": [],
    }

    helper.update_mcp_registration(
        client="antigravity",
        config_path=cfg_path,
        name="algo-evolve",
        command="algo-evolve-mcp",
        mode="uninstall",
    )
    after = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "algo-evolve" not in after["mcpServers"]
    assert "other-tool" in after["mcpServers"]


def test_json_mcp_registration_protects_unowned_server(
    tmp_path: pathlib.Path,
) -> None:
    """Refuses to overwrite an unrelated user-owned MCP server key."""
    helper = _load_install_config()
    cfg_path = tmp_path / "mcp_config.json"
    _seed_json_mcp_config(cfg_path)

    with pytest.raises(ValueError, match="not owned"):
        helper.update_mcp_registration(
            client="antigravity",
            config_path=cfg_path,
            name="other-tool",
            command="algo-evolve-mcp",
            mode="install",
        )


def _sample_codex_toml() -> str:
    """Returns a sample Codex TOML file with comments and another table."""
    return (
        "# User Codex settings\n"
        "[sandbox_workspace_write]\n"
        'writable_roots = ["/tmp/cache"]\n'
        "\n"
        "[mcp_servers.other]\n"
        'command = "other-mcp"\n'
        "args = []\n"
    )


def test_codex_toml_dry_run_install_and_idempotency(
    tmp_path: pathlib.Path,
) -> None:
    """Preserves Codex comments/tables across dry-run and idempotent install."""
    helper = _load_install_config()
    toml_path = tmp_path / "config.toml"
    original = _sample_codex_toml()
    toml_path.write_text(original, encoding="utf-8")

    dry = helper.update_mcp_registration(
        client="codex",
        config_path=toml_path,
        name="algo-evolve",
        command="algo-evolve-mcp",
        mode="install",
        dry_run=True,
    )
    assert dry["dry_run"] is True and dry["changed"] is True
    assert toml_path.read_text(encoding="utf-8") == original

    first = helper.update_mcp_registration(
        client="codex",
        config_path=toml_path,
        name="algo-evolve",
        command="algo-evolve-mcp",
    )
    assert first["changed"] is True
    installed_text = toml_path.read_text(encoding="utf-8")
    assert "# User Codex settings" in installed_text
    parsed = tomllib.loads(installed_text)
    assert parsed["sandbox_workspace_write"]["writable_roots"] == ["/tmp/cache"]
    assert parsed["mcp_servers"]["other"]["command"] == "other-mcp"
    assert parsed["mcp_servers"]["algo-evolve"] == {
        "command": "algo-evolve-mcp",
        "args": [],
    }
    second = helper.update_mcp_registration(
        client="codex",
        config_path=toml_path,
        name="algo-evolve",
        command="algo-evolve-mcp",
    )
    assert second["changed"] is False


def test_codex_toml_uninstall_and_ownership_protection(
    tmp_path: pathlib.Path,
) -> None:
    """Removes owned Codex entry while preserving comments and other servers."""
    helper = _load_install_config()
    toml_path = tmp_path / "config.toml"
    toml_path.write_text(_sample_codex_toml(), encoding="utf-8")

    helper.update_mcp_registration(
        client="codex",
        config_path=toml_path,
        name="algo-evolve",
        command="algo-evolve-mcp",
        mode="install",
    )
    with pytest.raises(ValueError, match="not owned"):
        helper.update_mcp_registration(
            client="codex",
            config_path=toml_path,
            name="other",
            command="algo-evolve-mcp",
            mode="install",
        )
    helper.update_mcp_registration(
        client="codex",
        config_path=toml_path,
        name="algo-evolve",
        command="algo-evolve-mcp",
        mode="uninstall",
    )
    after_text = toml_path.read_text(encoding="utf-8")
    assert "# User Codex settings" in after_text
    after_parsed = tomllib.loads(after_text)
    assert "algo-evolve" not in after_parsed.get("mcp_servers", {})
    assert after_parsed["mcp_servers"]["other"]["command"] == "other-mcp"


def test_install_config_cli_round_trip(tmp_path: pathlib.Path) -> None:
    """Verifies the CLI ``links`` and ``mcp`` entry points end-to-end."""
    helper = _load_install_config()
    source = _make_fake_skill(tmp_path)
    skill_target = tmp_path / "skills_out"
    mcp_cfg = tmp_path / ".claude.json"

    assert (
        helper.main(
            [
                "links",
                "--source",
                str(source),
                "--target",
                str(skill_target),
                "--skill",
                "algo-evolve",
            ]
        )
        == 0
    )
    assert (skill_target / "algo-evolve").is_symlink()

    assert (
        helper.main(
            [
                "mcp",
                "--client",
                "claude",
                "--config",
                str(mcp_cfg),
                "--name",
                "algo-evolve",
                "--command",
                "algo-evolve-mcp",
            ]
        )
        == 0
    )
    data = json.loads(mcp_cfg.read_text(encoding="utf-8"))
    assert data["mcpServers"]["algo-evolve"]["command"] == "algo-evolve-mcp"


def test_codex_toml_fallback_idempotent_with_following_table(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies fallback TOML writer stays idempotent with adjacent tables."""
    helper = _load_install_config()
    monkeypatch.setattr(helper, "_load_tomlkit", lambda: None)
    toml_path = tmp_path / "config.toml"
    toml_path.write_text(
        "# User settings\n"
        "[mcp_servers.algo-evolve]\n"
        'command = "algo-evolve-mcp"\n'
        "args = []\n"
        "\n"
        "[mcp_servers.other]\n"
        'command = "other-mcp"\n'
        "args = []\n",
        encoding="utf-8",
    )

    first = helper.update_mcp_registration(
        client="codex",
        config_path=toml_path,
        name="algo-evolve",
        command="algo-evolve-mcp",
        mode="install",
    )
    assert first["changed"] is False

    removed = helper.update_mcp_registration(
        client="codex",
        config_path=toml_path,
        name="algo-evolve",
        command="algo-evolve-mcp",
        mode="uninstall",
    )
    assert removed["changed"] is True
    after_text = toml_path.read_text(encoding="utf-8")
    assert "# User settings" in after_text
    parsed = tomllib.loads(after_text)
    assert "algo-evolve" not in parsed.get("mcp_servers", {})
    assert parsed["mcp_servers"]["other"]["command"] == "other-mcp"
