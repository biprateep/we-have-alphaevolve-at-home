#!/usr/bin/env python3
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

"""Ownership-aware skill symlink and MCP config transaction helper.

Provides locked, atomic JSON/TOML MCP registration and symlink management for
Antigravity, Claude Code, and OpenAI Codex without touching unrelated user
entries or installing any coding-agent CLI binaries.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
import contextlib
import fcntl
import importlib
import json
import os
import pathlib
import re
import sys
import tempfile
from typing import Any

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_TOML_SECTION_RE = re.compile(r"^\s*\[([^\[\]]+)\]\s*(?:#.*)?$")
_TOML_KV_RE = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*=\s*(.+?)\s*(?:#.*)?$")
_SKILL_RECEIPT_NAME = ".algo-evolve-links.json"


def atomic_write(path: pathlib.Path, text: str) -> None:
    """Atomically replaces ``path`` with UTF-8 ``text`` preserving file mode.

    Args:
      path: Destination file path.
      text: Complete UTF-8 file contents to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = pathlib.Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            if path.exists():
                os.fchmod(stream.fileno(), path.stat().st_mode & 0o777)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


@contextlib.contextmanager
def advisory_lock(path: pathlib.Path, dry_run: bool) -> Iterator[None]:
    """Serializes installer transactions with ``fcntl.flock`` unless dry-run.

    Args:
      path: Target config file or directory being updated.
      dry_run: When True, skips creating or acquiring lock files.

    Yields:
      Control while the exclusive advisory lock is held.
    """
    if dry_run:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = pathlib.Path(f"{path}.algo-evolve.lock")
    with lock_path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def read_json_object(path: pathlib.Path) -> dict[str, Any]:
    """Reads a JSON object file, treating missing or empty files as ``{}``.

    Args:
      path: Path to a JSON object file.

    Returns:
      Parsed JSON dictionary.

    Raises:
      ValueError: If the file contains invalid JSON or a non-object root.
    """
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Malformed JSON in {path}: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return parsed


def _load_tomlkit() -> Any | None:
    """Imports ``tomlkit`` dynamically when available in the active env."""
    try:
        return importlib.import_module("tomlkit")
    except ImportError:
        return None


def _validate_safe_name(name: str) -> str:
    """Validates a skill or MCP server name against path traversal."""
    if not _SAFE_NAME_RE.fullmatch(name):
        raise ValueError(f"Invalid identifier {name!r}.")
    return name


def _is_owned_launcher(
    entry: Any,
    receipt: Any,
    desired: Mapping[str, Any],
) -> bool:
    """Returns whether an existing MCP server entry belongs to this tool."""
    if not isinstance(entry, Mapping):
        return False
    actual = {
        "command": entry.get("command"),
        "args": list(entry.get("args", [])),
    }
    if actual == dict(desired):
        return True
    if not isinstance(receipt, Mapping):
        return False
    expected_receipt = {
        "command": receipt.get("command"),
        "args": list(receipt.get("args", [])),
    }
    return actual == expected_receipt


def _toml_table_header(name: str) -> str:
    """Formats a Codex ``[mcp_servers.<name>]`` TOML table header."""
    return f"[mcp_servers.{name}]"


def _parse_fallback_toml_section(
    lines: Sequence[str],
    header: str,
) -> tuple[int, int, dict[str, Any]] | None:
    """Locates an exact TOML section and parses ``command`` / ``args``."""
    target_key = header.strip("[]").strip()
    start: int | None = None
    end = len(lines)
    for idx, line in enumerate(lines):
        match = _TOML_SECTION_RE.match(line)
        if not match:
            continue
        section_name = match.group(1).strip()
        if start is None and section_name == target_key:
            start = idx
        elif start is not None:
            end = idx
            break
    if start is None:
        return None
    entry: dict[str, Any] = {}
    for line in lines[start + 1 : end]:
        kv_match = _TOML_KV_RE.match(line)
        if not kv_match:
            continue
        key, raw_val = kv_match.group(1), kv_match.group(2)
        if key in ("command", "args"):
            with contextlib.suppress(json.JSONDecodeError):
                entry[key] = json.loads(raw_val)
    return (start, end, entry)


def _render_toml_section(name: str, desired: Mapping[str, Any]) -> list[str]:
    """Renders a minimal Codex TOML section for an owned MCP server."""
    cmd_json = json.dumps(str(desired["command"]))
    args_json = json.dumps(list(desired["args"]))
    return [
        _toml_table_header(name),
        f"command = {cmd_json}",
        f"args = {args_json}",
    ]


def _update_codex_toml_fallback(
    path: pathlib.Path,
    name: str,
    desired: Mapping[str, Any],
    receipt: Any,
    mode: str,
) -> tuple[str | None, bool]:
    """Updates Codex TOML without ``tomlkit``, preserving all other lines."""
    raw = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = raw.splitlines()
    found = _parse_fallback_toml_section(lines, _toml_table_header(name))
    if found is not None:
        start, end, existing = found
        if not _is_owned_launcher(existing, receipt, desired):
            raise ValueError(
                f"{path}: {name} is not owned by this installation; "
                "left unchanged."
            )
        if mode == "uninstall":
            before = list(lines[:start])
            after = list(lines[end:])
            while before and not before[-1].strip() and after:
                before.pop()
            if before and after:
                before.append("")
            updated = before + after
            text = "\n".join(updated).rstrip("\n")
            return (f"{text}\n" if text else "", True)
        if existing == dict(desired):
            return (None, False)
        trailing_blanks = 0
        body_end = end
        while body_end > start + 1 and not lines[body_end - 1].strip():
            body_end -= 1
            trailing_blanks += 1
        rendered = _render_toml_section(name, desired) + [""] * trailing_blanks
        updated = lines[:start] + rendered + lines[end:]
        return ("\n".join(updated).rstrip("\n") + "\n", True)
    if mode == "uninstall":
        return (None, False)
    rendered = _render_toml_section(name, desired)
    if lines and lines[-1].strip():
        lines.append("")
    updated = lines + rendered
    return ("\n".join(updated).rstrip("\n") + "\n", True)


def _update_codex_toml_with_tomlkit(
    tomlkit_mod: Any,
    path: pathlib.Path,
    name: str,
    desired: Mapping[str, Any],
    receipt: Any,
    mode: str,
) -> tuple[str | None, bool]:
    """Updates Codex TOML using ``tomlkit`` to preserve comments and style."""
    raw = path.read_text(encoding="utf-8") if path.exists() else ""
    doc = tomlkit_mod.parse(raw)
    servers = doc.get("mcp_servers")
    if servers is None:
        if mode == "uninstall":
            return (None, False)
        servers = tomlkit_mod.table()
        doc["mcp_servers"] = servers
    if not isinstance(servers, MutableMapping):
        raise ValueError(f"{path}: mcp_servers must be a TOML table.")
    if name in servers:
        if not _is_owned_launcher(servers[name], receipt, desired):
            raise ValueError(
                f"{path}: {name} is not owned by this installation; "
                "left unchanged."
            )
        if mode == "uninstall":
            del servers[name]
            return (tomlkit_mod.dumps(doc), True)
        entry = servers[name]
        changed = any(entry.get(k) != v for k, v in desired.items())
        if changed:
            entry["command"] = desired["command"]
            entry["args"] = list(desired["args"])
            return (tomlkit_mod.dumps(doc), True)
        return (None, False)
    if mode == "uninstall":
        return (None, False)
    table = tomlkit_mod.table()
    table["command"] = desired["command"]
    table["args"] = list(desired["args"])
    servers[name] = table
    return (tomlkit_mod.dumps(doc), True)


def _update_json_mcp_doc(
    path: pathlib.Path,
    name: str,
    desired: Mapping[str, Any],
    receipt: Any,
    mode: str,
) -> tuple[str | None, bool]:
    """Updates an Antigravity or Claude JSON MCP config safely."""
    doc = read_json_object(path)
    servers = doc.get("mcpServers")
    if servers is None:
        if mode == "uninstall":
            return (None, False)
        servers = {}
        doc["mcpServers"] = servers
    if not isinstance(servers, dict):
        raise ValueError(f"{path}: mcpServers must be a JSON object.")
    if name in servers:
        if not _is_owned_launcher(servers[name], receipt, desired):
            raise ValueError(
                f"{path}: {name} is not owned by this installation; "
                "left unchanged."
            )
        if mode == "uninstall":
            del servers[name]
            return (f"{json.dumps(doc, indent=2)}\n", True)
        entry = servers[name]
        changed = any(entry.get(k) != v for k, v in desired.items())
        if changed:
            entry.update(desired)
            return (f"{json.dumps(doc, indent=2)}\n", True)
        return (None, False)
    if mode == "uninstall":
        return (None, False)
    servers[name] = dict(desired)
    return (f"{json.dumps(doc, indent=2)}\n", True)


def _persist_mcp_update(
    *,
    config_path: pathlib.Path,
    receipt_path: pathlib.Path,
    receipts: dict[str, Any],
    name: str,
    desired: Mapping[str, Any],
    mode: str,
    serialized: str | None,
    changed: bool,
) -> None:
    """Atomically writes updated MCP config and ownership receipt files."""
    if changed and serialized is not None:
        atomic_write(config_path, serialized)
    if mode == "install":
        receipts[name] = dict(desired)
        atomic_write(receipt_path, f"{json.dumps(receipts, indent=2)}\n")
        return
    if name in receipts:
        receipts.pop(name, None)
        if receipts:
            atomic_write(receipt_path, f"{json.dumps(receipts, indent=2)}\n")
        else:
            receipt_path.unlink(missing_ok=True)


def _compute_mcp_update(
    *,
    client: str,
    config_path: pathlib.Path,
    name: str,
    desired: Mapping[str, Any],
    receipt: Any,
    mode: str,
) -> tuple[str | None, bool]:
    """Dispatches client-specific MCP config update logic."""
    if client == "codex":
        tomlkit_mod = _load_tomlkit()
        if tomlkit_mod is not None:
            return _update_codex_toml_with_tomlkit(
                tomlkit_mod, config_path, name, desired, receipt, mode
            )
        return _update_codex_toml_fallback(
            config_path, name, desired, receipt, mode
        )
    if client in ("antigravity", "claude"):
        return _update_json_mcp_doc(config_path, name, desired, receipt, mode)
    raise ValueError(f"Unsupported MCP client {client!r}.")


def update_mcp_registration(
    *,
    client: str,
    config_path: pathlib.Path,
    name: str,
    command: str,
    args: Sequence[str] = (),
    mode: str = "install",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Installs or removes an owned MCP registration atomically.

    Args:
      client: Target client format (``antigravity``, ``claude``, or ``codex``).
      config_path: Destination MCP configuration file path.
      name: MCP server registration key (e.g., ``algo-evolve``).
      command: Executable path or binary name launched by the harness.
      args: Optional CLI arguments forwarded to ``command``.
      mode: Operation mode (``install`` or ``uninstall``).
      dry_run: If True, validates ownership without modifying any file.

    Returns:
      Summary dictionary with ``client``, ``config_path``, ``name``, ``mode``,
      ``changed``, and ``dry_run``.

    Raises:
      ValueError: If an existing entry with ``name`` is not owned by this
        installer or if the config file is malformed.
    """
    _validate_safe_name(name)
    desired = {"command": command, "args": list(args)}
    receipt_path = pathlib.Path(f"{config_path}.algo-evolve.json")
    with advisory_lock(config_path, dry_run):
        receipts = read_json_object(receipt_path)
        serialized, changed = _compute_mcp_update(
            client=client,
            config_path=config_path,
            name=name,
            desired=desired,
            receipt=receipts.get(name),
            mode=mode,
        )
        if not dry_run:
            _persist_mcp_update(
                config_path=config_path,
                receipt_path=receipt_path,
                receipts=receipts,
                name=name,
                desired=desired,
                mode=mode,
                serialized=serialized,
                changed=changed,
            )
    return {
        "client": client,
        "config_path": str(config_path),
        "name": name,
        "mode": mode,
        "changed": changed,
        "dry_run": dry_run,
    }


def _resolved_link_target(link_path: pathlib.Path) -> pathlib.Path:
    """Resolves a symlink's target path relative to its parent directory."""
    raw = pathlib.Path(os.readlink(link_path))
    return (raw if raw.is_absolute() else link_path.parent / raw).resolve()


def _is_owned_symlink(
    link_path: pathlib.Path,
    expected_source: pathlib.Path,
    recorded_source: str | None,
) -> bool:
    """Checks whether ``link_path`` is an owned symlink for this skill."""
    if not link_path.is_symlink():
        return False
    actual = _resolved_link_target(link_path)
    if actual == expected_source.resolve():
        return True
    if recorded_source:
        recorded = pathlib.Path(recorded_source).resolve()
        if actual == recorded:
            return True
    return False


def update_skill_link(
    *,
    source_dir: pathlib.Path,
    target_dir: pathlib.Path,
    skill_name: str,
    mode: str = "install",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Installs or removes an ownership-checked skill symlink atomically.

    Args:
      source_dir: Skill directory containing ``SKILL.md``.
      target_dir: Harness skills directory where the symlink is placed.
      skill_name: Symlink name created inside ``target_dir``.
      mode: Operation mode (``install`` or ``uninstall``).
      dry_run: If True, validates ownership without modifying the filesystem.

    Returns:
      Summary dictionary with ``link_path``, ``source_dir``, ``mode``,
      ``changed``, and ``dry_run``.

    Raises:
      ValueError: If ``source_dir`` lacks ``SKILL.md`` on install or if an
        unowned file or symlink already occupies ``target_dir / skill_name``.
    """
    _validate_safe_name(skill_name)
    resolved_source = source_dir.expanduser().resolve()
    if mode == "install" and not (resolved_source / "SKILL.md").is_file():
        raise ValueError(f"Skill directory lacks SKILL.md: {resolved_source}")
    resolved_target_dir = target_dir.expanduser()
    link_path = resolved_target_dir / skill_name
    receipt_path = resolved_target_dir / _SKILL_RECEIPT_NAME
    with advisory_lock(resolved_target_dir, dry_run):
        receipts = read_json_object(receipt_path)
        recorded = receipts.get(skill_name)
        exists = link_path.exists() or link_path.is_symlink()
        if exists and not _is_owned_symlink(
            link_path, resolved_source, recorded
        ):
            raise ValueError(
                f"{link_path} exists and is not owned by this installation; "
                "left unchanged."
            )
        changed = _apply_link_change(
            link_path=link_path,
            resolved_source=resolved_source,
            receipt_path=receipt_path,
            receipts=receipts,
            skill_name=skill_name,
            mode=mode,
            dry_run=dry_run,
            exists=exists,
        )
    return {
        "link_path": str(link_path),
        "source_dir": str(resolved_source),
        "mode": mode,
        "changed": changed,
        "dry_run": dry_run,
    }


def _apply_link_change(
    *,
    link_path: pathlib.Path,
    resolved_source: pathlib.Path,
    receipt_path: pathlib.Path,
    receipts: dict[str, Any],
    skill_name: str,
    mode: str,
    dry_run: bool,
    exists: bool,
) -> bool:
    """Executes the validated symlink install or uninstall mutation."""
    if mode == "uninstall":
        if not exists:
            return False
        if not dry_run:
            link_path.unlink(missing_ok=True)
            receipts.pop(skill_name, None)
            if receipts:
                atomic_write(
                    receipt_path, f"{json.dumps(receipts, indent=2)}\n"
                )
            else:
                receipt_path.unlink(missing_ok=True)
        return True

    already_current = (
        exists
        and link_path.is_symlink()
        and _resolved_link_target(link_path) == resolved_source
    )
    if already_current:
        if not dry_run and receipts.get(skill_name) != str(resolved_source):
            receipts[skill_name] = str(resolved_source)
            atomic_write(receipt_path, f"{json.dumps(receipts, indent=2)}\n")
        return False
    if not dry_run:
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if exists:
            link_path.unlink()
        link_path.symlink_to(resolved_source)
        receipts[skill_name] = str(resolved_source)
        atomic_write(receipt_path, f"{json.dumps(receipts, indent=2)}\n")
    return True


def _build_parser() -> argparse.ArgumentParser:
    """Builds the CLI parser for ``scripts/install_config.py``."""
    parser = argparse.ArgumentParser(
        prog="install_config.py",
        description="Ownership-aware skill symlink and MCP config helper.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    mcp_cmd = sub.add_parser("mcp", help="Update an MCP client configuration.")
    mcp_cmd.add_argument(
        "--client", choices=("antigravity", "claude", "codex"), required=True
    )
    mcp_cmd.add_argument("--config", type=pathlib.Path, required=True)
    mcp_cmd.add_argument("--name", default="algo-evolve")
    mcp_cmd.add_argument("--command", required=True)
    mcp_cmd.add_argument("--arg", action="append", default=[])
    mcp_cmd.add_argument(
        "--mode", choices=("install", "uninstall"), default="install"
    )
    mcp_cmd.add_argument("--dry-run", action="store_true")

    link_cmd = sub.add_parser("links", help="Update a skill symlink.")
    link_cmd.add_argument("--source", type=pathlib.Path, required=True)
    link_cmd.add_argument("--target", type=pathlib.Path, required=True)
    link_cmd.add_argument("--skill", default="algo-evolve")
    link_cmd.add_argument(
        "--mode", choices=("install", "uninstall"), default="install"
    )
    link_cmd.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``scripts/install_config.py``.

    Args:
      argv: Optional command-line arguments.

    Returns:
      Exit code (``0`` on success, ``1`` on validation/ownership error).
    """
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        if args.subcommand == "mcp":
            result = update_mcp_registration(
                client=args.client,
                config_path=args.config,
                name=args.name,
                command=args.command,
                args=args.arg,
                mode=args.mode,
                dry_run=args.dry_run,
            )
            prefix = "[dry-run] " if args.dry_run else ""
            status = "updated" if result["changed"] else "unchanged"
            print(
                f"  {prefix}{args.client}: {args.mode} {args.name} "
                f"({status}: {args.config})"
            )
            return 0

        result = update_skill_link(
            source_dir=args.source,
            target_dir=args.target,
            skill_name=args.skill,
            mode=args.mode,
            dry_run=args.dry_run,
        )
        prefix = "[dry-run] " if args.dry_run else ""
        status = "updated" if result["changed"] else "unchanged"
        print(
            f"  {prefix}skill: {args.mode} {args.skill} "
            f"({status}: {result['link_path']})"
        )
        return 0
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
