"""Project-relative paths and explicit configuration validation."""

from pathlib import Path

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def project_path(value) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_config(value) -> dict:
    path = project_path(value)
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError(f"Expected a schema_version: 1 YAML mapping: {path}")
    return config


def finite_float(value, name: str, *, minimum=None) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    number = float(value)
    if not np.isfinite(number) or (minimum is not None and number < minimum):
        raise ValueError(f"Invalid {name}: {value!r}")
    return number


def positive_integer(value, name: str) -> int:
    number = finite_float(value, name, minimum=1)
    if number != int(number):
        raise ValueError(f"{name} must be an integer")
    return int(number)
