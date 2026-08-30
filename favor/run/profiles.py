"""Load explicit, versioned runtime profiles without changing core defaults."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from run.config import RDConfig


class ProfileError(ValueError):
    """Raised when a profile is malformed or targets an unsupported setting."""


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ProfileError(f"Unable to read profile: {path}") from exc
    except yaml.YAMLError as exc:
        raise ProfileError(f"Invalid YAML profile: {path}") from exc

    if not isinstance(raw, dict):
        raise ProfileError("Profile root must be a mapping.")
    return raw


def _apply_section(cfg: RDConfig, section_name: str, values: Mapping[str, Any]) -> None:
    if not hasattr(cfg, section_name):
        raise ProfileError(f"Unsupported config section: {section_name}")
    target = getattr(cfg, section_name)
    if not isinstance(values, Mapping):
        raise ProfileError(f"Profile section {section_name} must be a mapping.")

    for field, value in values.items():
        if not hasattr(target, field):
            raise ProfileError(f"Unsupported profile field: {section_name}.{field}")
        setattr(target, field, value)


def apply_profile(cfg: RDConfig, profile_path: Path) -> dict[str, Any]:
    """Apply a profile to cfg and return non-runtime metadata for logging."""
    raw = _load_yaml(profile_path)
    name = raw.get("name")
    description = raw.get("description")
    if not isinstance(name, str) or not isinstance(description, str):
        raise ProfileError("Profile requires string name and description fields.")

    allowed_sections = {
        "data_split",
        "stage1",
        "stage2",
        "stage3",
        "stage4",
        "refinement",
        "pipeline_control",
    }
    for section_name, values in raw.get("config", {}).items():
        if section_name not in allowed_sections:
            raise ProfileError(f"Unsupported profile config section: {section_name}")
        _apply_section(cfg, section_name, values)

    return {
        "name": name,
        "description": description,
        "agent_temperatures": raw.get("agent_temperatures", {}),
        "source": raw.get("source", ""),
    }


def apply_named_profile(cfg: RDConfig, name: str) -> dict[str, Any]:
    """Apply a bundled profile, or leave cfg unchanged for core-default."""
    if name == "core-default":
        return {
            "name": name,
            "description": "Historical source defaults; no profile override applied.",
            "agent_temperatures": {},
            "source": "",
        }
    if name != "paper_2026":
        raise ProfileError(f"Unknown profile: {name}")
    return apply_profile(cfg, _repository_root() / "configs" / "paper_2026.yaml")
