# Copyright 2026 Local AlphaEvolve Contributors.
# SPDX-License-Identifier: Apache-2.0
"""User-owned reusable backend and ensemble profile persistence."""

from collections.abc import Mapping
import contextlib
import copy
import os
import pathlib
import tempfile
from typing import Any

import yaml

from local_alphaevolve import config
from local_alphaevolve import exceptions

_LLM_SHORTHAND_KEYS: frozenset[str] = frozenset(
    {
        "backend",
        "name",
        "executable",
        "model",
        "effort",
        "timeout_seconds",
        "use_json_schema",
        "extra_args",
        "command_template",
        "api_base",
        "api_key_env",
        "weight",
        "max_retries",
        "retry_base_delay_seconds",
        "retry_max_delay_seconds",
        "mock_responses",
        "system_prompt",
        "isolate_harness",
        "tier",
        "cost_weight",
    }
)
_EVOLUTION_SHORTHAND_KEYS: frozenset[str] = frozenset(
    {"ensemble_strategy", "prompt_style", "max_workers"}
)
_ARCHIVE_SHORTHAND_KEYS: frozenset[str] = frozenset(
    {"selection_strategy", "puct_c", "puct_backprop_on_failure"}
)


def get_profiles_path(
    profiles_path: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolves the YAML path used to store reusable user profiles.

    Checks ``profiles_path`` first, then the ``ALGO_EVOLVE_PROFILES_PATH``
    environment variable, and defaults to
    ``~/.config/algo-evolve/profiles.yaml``.

    Args:
      profiles_path: Optional explicit path override.

    Returns:
      Resolved :class:`pathlib.Path` for the profiles YAML file.
    """
    if profiles_path is not None:
        return pathlib.Path(profiles_path).expanduser()
    env_override = os.environ.get("ALGO_EVOLVE_PROFILES_PATH", "").strip()
    if env_override:
        return pathlib.Path(env_override).expanduser()
    return pathlib.Path.home() / ".config" / "algo-evolve" / "profiles.yaml"


def _validate_profile_name(name: str) -> str:
    """Validates and normalizes a non-empty profile name."""
    cleaned = name.strip() if isinstance(name, str) else ""
    if not cleaned:
        raise exceptions.ConfigError("Profile name must be a non-empty string.")
    return cleaned


def _atomic_write_profiles(
    path: pathlib.Path,
    profiles: Mapping[str, Mapping[str, Any]],
) -> None:
    """Atomically writes profiles to ``path`` via temp file and replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "profiles": {
            key: copy.deepcopy(dict(value)) for key, value in profiles.items()
        }
    }
    serialized = yaml.safe_dump(payload, sort_keys=False)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".profiles_",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except OSError as error:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise exceptions.ConfigError(
            f"Failed to write profiles file {path}: {error}"
        ) from error


def list_profiles(
    profiles_path: pathlib.Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Loads all saved profiles from the user's profiles YAML file.

    Args:
      profiles_path: Optional path override for the profiles YAML file.

    Returns:
      Dictionary mapping profile names to their configuration mappings.

    Raises:
      exceptions.ConfigError: If the profiles file exists but is unreadable or
        malformed.
    """
    path = get_profiles_path(profiles_path)
    if not path.is_file():
        return {}
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise exceptions.ConfigError(
            f"Failed to read profiles file {path}: {error}"
        ) from error
    if loaded is None:
        return {}
    if not isinstance(loaded, Mapping):
        raise exceptions.ConfigError(
            f"Profiles file {path} must contain a YAML mapping."
        )
    raw_profiles = (
        loaded["profiles"]
        if "profiles" in loaded and isinstance(loaded["profiles"], Mapping)
        else loaded
    )
    result: dict[str, dict[str, Any]] = {}
    for key, value in raw_profiles.items():
        if not isinstance(value, Mapping):
            raise exceptions.ConfigError(
                f"Profile {key!r} in {path} must be a mapping."
            )
        result[str(key)] = copy.deepcopy(dict(value))
    return result


def load_profile(
    name: str,
    profiles_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Loads one named profile from the profiles YAML store.

    Args:
      name: Name of the profile to load.
      profiles_path: Optional path override for the profiles YAML file.

    Returns:
      Deep copy of the stored profile mapping.

    Raises:
      exceptions.ConfigError: If the profile name is blank or not found.
    """
    profile_name = _validate_profile_name(name)
    profiles = list_profiles(profiles_path)
    if profile_name not in profiles:
        path = get_profiles_path(profiles_path)
        raise exceptions.ConfigError(
            f"Profile {profile_name!r} not found in {path}."
        )
    return copy.deepcopy(profiles[profile_name])


def save_profile(
    name: str,
    profile_data: Mapping[str, Any],
    profiles_path: pathlib.Path | None = None,
) -> pathlib.Path:
    """Saves or updates a named profile atomically on disk.

    Args:
      name: Unique profile name.
      profile_data: Mapping describing backend, ensemble, or search overrides.
      profiles_path: Optional path override for the profiles YAML file.

    Returns:
      Path to the written profiles YAML file.

    Raises:
      exceptions.ConfigError: If inputs are invalid or the write fails.
    """
    profile_name = _validate_profile_name(name)
    if not isinstance(profile_data, Mapping):
        raise exceptions.ConfigError(
            f"profile_data must be a mapping, got "
            f"{type(profile_data).__name__}."
        )
    path = get_profiles_path(profiles_path)
    profiles = list_profiles(path)
    profiles[profile_name] = copy.deepcopy(dict(profile_data))
    _atomic_write_profiles(path, profiles)
    return path


def delete_profile(
    name: str,
    profiles_path: pathlib.Path | None = None,
) -> bool:
    """Deletes a named profile from the profiles YAML store.

    Args:
      name: Name of the profile to remove.
      profiles_path: Optional path override for the profiles YAML file.

    Returns:
      True if the profile existed and was removed, or False otherwise.

    Raises:
      exceptions.ConfigError: If the profile name is blank or writing fails.
    """
    profile_name = _validate_profile_name(name)
    path = get_profiles_path(profiles_path)
    profiles = list_profiles(path)
    if profile_name not in profiles:
        return False
    del profiles[profile_name]
    _atomic_write_profiles(path, profiles)
    return True


def _merge_llm_section(
    merged: dict[str, Any],
    profile: Mapping[str, Any],
) -> None:
    """Applies single-backend or ensemble LLM fields from ``profile``."""
    has_ensemble = (
        "llm_ensemble" in profile and profile["llm_ensemble"] is not None
    )
    shorthand_llm = {
        key: copy.deepcopy(profile[key])
        for key in _LLM_SHORTHAND_KEYS
        if key in profile
    }
    raw_llm = profile.get("llm")
    if raw_llm is not None:
        if not isinstance(raw_llm, Mapping):
            raise exceptions.ConfigError("Profile 'llm' must be a mapping.")
        merged["llm"].update(copy.deepcopy(dict(raw_llm)))
    if shorthand_llm:
        merged["llm"].update(shorthand_llm)

    if has_ensemble:
        raw_ens = profile["llm_ensemble"]
        if not isinstance(raw_ens, (list, tuple)):
            raise exceptions.ConfigError(
                "Profile 'llm_ensemble' must be a list of backend mappings."
            )
        merged["llm_ensemble"] = [copy.deepcopy(dict(arm)) for arm in raw_ens]
        if raw_llm is None and not shorthand_llm and merged["llm_ensemble"]:
            merged["llm"].update(copy.deepcopy(merged["llm_ensemble"][0]))
    elif raw_llm is not None or shorthand_llm:
        merged["llm_ensemble"] = []


def apply_profile_to_config(
    task_config: config.TaskConfig,
    profile_name: str,
    profiles_path: pathlib.Path | None = None,
) -> config.TaskConfig:
    """Applies a saved profile onto a ``TaskConfig`` and validates the result.

    Supports both single-backend profiles (nested ``llm`` mapping or flat
    backend fields) and multi-backend ensemble profiles (``llm_ensemble``), as
    well as optional ``evolution`` and ``archive`` overrides.

    Args:
      task_config: Base task configuration to overlay.
      profile_name: Name of the saved profile to apply.
      profiles_path: Optional path override for the profiles YAML file.

    Returns:
      A new validated :class:`config.TaskConfig` with the profile applied.

    Raises:
      exceptions.ConfigError: If the profile is missing or produces an invalid
        configuration.
    """
    profile = load_profile(profile_name, profiles_path=profiles_path)
    merged = copy.deepcopy(task_config.to_dict())
    _merge_llm_section(merged, profile)

    raw_evolution = profile.get("evolution")
    if raw_evolution is not None:
        if not isinstance(raw_evolution, Mapping):
            raise exceptions.ConfigError(
                "Profile 'evolution' must be a mapping."
            )
        merged["evolution"].update(copy.deepcopy(dict(raw_evolution)))
    for key in _EVOLUTION_SHORTHAND_KEYS:
        if key in profile:
            merged["evolution"][key] = copy.deepcopy(profile[key])

    raw_archive = profile.get("archive")
    if raw_archive is not None:
        if not isinstance(raw_archive, Mapping):
            raise exceptions.ConfigError("Profile 'archive' must be a mapping.")
        merged["archive"].update(copy.deepcopy(dict(raw_archive)))
    for key in _ARCHIVE_SHORTHAND_KEYS:
        if key in profile:
            merged["archive"][key] = copy.deepcopy(profile[key])

    return config.TaskConfig.from_dict(merged)
