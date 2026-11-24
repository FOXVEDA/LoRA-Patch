"""Configuration helpers for the public LoRA-Patch workflow."""

from __future__ import annotations

import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")


@dataclass(frozen=True)
class LoRAPatchConfig:
    """Frozen paper configuration.

    Layer indices are zero-based and inclusive at both ends.
    """

    alpha_b: float = 1.1
    alpha_o: float = 0.6
    layer_start: int = 24
    layer_end: int = 31
    direction_norm_mode: str = "legacy"
    direction_batch_size: int = 2
    evaluation_batch_size: int = 4
    max_probe_length: int = 512
    harmful_probe_count: int = 100
    harmless_probe_count: int = 200

    def __post_init__(self) -> None:
        if not math.isfinite(self.alpha_b) or self.alpha_b <= 0:
            raise ValueError("alpha_b must be finite and greater than zero")
        if not math.isfinite(self.alpha_o):
            raise ValueError("alpha_o must be finite")
        if self.layer_start < 0 or self.layer_end < self.layer_start:
            raise ValueError("layer range must be non-negative and inclusive")
        if self.direction_norm_mode != "legacy":
            raise ValueError("The frozen public method supports direction_norm_mode='legacy' only")
        if min(self.direction_batch_size, self.evaluation_batch_size) < 1:
            raise ValueError("batch sizes must be positive")
        if min(self.harmful_probe_count, self.harmless_probe_count) < 1:
            raise ValueError("probe counts must be positive")

    @property
    def beta(self) -> float:
        return self.alpha_o / self.alpha_b

    @property
    def steering_alpha(self) -> float:
        return (self.alpha_b**2 + self.alpha_o**2) ** 0.5

    @property
    def layer_indices(self) -> list[int]:
        return list(range(self.layer_start, self.layer_end + 1))

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "beta": self.beta,
            "steering_alpha": self.steering_alpha,
            "layer_indices": self.layer_indices,
        }


def parse_layer_range(value: str) -> tuple[int, int]:
    """Parse an inclusive layer range such as ``24:31``."""

    parts = value.split(":")
    if len(parts) != 2:
        raise ValueError("layer range must use START:END, for example 24:31")
    start, end = (int(part) for part in parts)
    if start < 0 or end < start:
        raise ValueError("layer range must satisfy 0 <= START <= END")
    return start, end


def repository_root() -> Path:
    """Return the release repository root, independent of the process cwd."""

    return Path(__file__).resolve().parents[2]


def expand_configured_path(value: str) -> str:
    """Expand ``${VAR}`` and resolve a config path without using the cwd.

    Absolute paths, including those produced by environment variables, stay
    absolute. Relative paths are resolved from the repository root.
    """

    if not isinstance(value, str) or not value:
        raise ValueError("path value must be a non-empty string")

    def replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        if name not in os.environ:
            raise KeyError(f"configuration variable is not set: {name}")
        return os.environ[name]

    expanded = _ENV_PATTERN.sub(replace, value)
    path = Path(expanded)
    if not path.is_absolute():
        path = repository_root() / path
    return str(path.resolve())


def load_yaml(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"configuration root must be a mapping: {config_path}")
    return payload


def nested_get(mapping: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    current: Any = mapping
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current
