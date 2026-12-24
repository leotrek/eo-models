"""Strict JSON configuration parsing and validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from single_patch_onnx.errors import ConfigError

SUPPORTED_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class InputConfig:
    """Validated input tensor contract for a single float32 NCHW patch."""

    name: str
    layout: Literal["NCHW"]
    dtype: Literal["float32"]
    shape: tuple[int, int, int, int]
    band_order: tuple[str, ...]

    @property
    def chw_shape(self) -> tuple[int, int, int]:
        """Expected CHW patch shape before batch dimension expansion."""
        return (self.shape[1], self.shape[2], self.shape[3])

    def to_dict(self) -> dict[str, Any]:
        """Serialize input configuration to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "layout": self.layout,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "band_order": list(self.band_order),
        }


@dataclass(frozen=True, slots=True)
class OutputConfig:
    """Validated fixed-shape output tensor contract."""

    name: str
    dtype: Literal["float32"]
    shape: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize output configuration to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
        }


@dataclass(frozen=True, slots=True)
class InferenceConfig:
    """Top-level validated configuration for single-patch ONNX inference."""

    schema_version: str
    input: InputConfig
    output: OutputConfig

    def to_dict(self) -> dict[str, Any]:
        """Serialize full configuration to a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "input": self.input.to_dict(),
            "output": self.output.to_dict(),
        }


def _reject_json_constant(token: str) -> Any:
    raise ConfigError(f"Non-standard JSON constant {token!r} is not permitted in config")


def _require_dict(value: Any, *, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{context} must be a JSON object")
    return value


def _require_exact_keys(mapping: dict[str, Any], expected: set[str], *, context: str) -> None:
    keys = set(mapping.keys())
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing:
        raise ConfigError(f"{context} is missing required keys: {missing}")
    if extra:
        raise ConfigError(f"{context} contains unsupported keys: {extra}")


def _require_non_empty_str(value: Any, *, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context} must be a non-empty string")
    if value != value.strip():
        raise ConfigError(f"{context} must not have leading or trailing whitespace")
    return value


def _require_positive_int(value: Any, *, context: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"{context} must be a positive integer, got {value!r}")
    return value


def _parse_input_config(raw: Any) -> InputConfig:
    mapping = _require_dict(raw, context="config.input")
    _require_exact_keys(
        mapping,
        {"name", "layout", "dtype", "shape", "band_order"},
        context="config.input",
    )

    name = _require_non_empty_str(mapping["name"], context="config.input.name")
    layout = mapping["layout"]
    if layout != "NCHW":
        raise ConfigError(f"config.input.layout must be 'NCHW', got {layout!r}")

    dtype = mapping["dtype"]
    if dtype != "float32":
        raise ConfigError(f"config.input.dtype must be 'float32', got {dtype!r}")

    raw_shape = mapping["shape"]
    if not isinstance(raw_shape, list) or len(raw_shape) != 4:
        raise ConfigError("config.input.shape must be a 4-element list [1, C, H, W]")
    shape_vals = tuple(
        _require_positive_int(dim, context=f"config.input.shape[{idx}]")
        for idx, dim in enumerate(raw_shape)
    )
    if shape_vals[0] != 1:
        raise ConfigError(f"config.input.shape[0] (batch size) must be 1, got {shape_vals[0]}")
    shape: tuple[int, int, int, int] = (
        shape_vals[0],
        shape_vals[1],
        shape_vals[2],
        shape_vals[3],
    )

    raw_bands = mapping["band_order"]
    if not isinstance(raw_bands, list):
        raise ConfigError("config.input.band_order must be a list of strings")
    bands = tuple(
        _require_non_empty_str(band, context=f"config.input.band_order[{idx}]")
        for idx, band in enumerate(raw_bands)
    )
    if len(bands) != shape[1]:
        raise ConfigError(
            f"config.input.band_order length ({len(bands)}) must match channel count ({shape[1]})"
        )
    if len(set(bands)) != len(bands):
        raise ConfigError("config.input.band_order must not contain duplicate band names")

    return InputConfig(
        name=name,
        layout="NCHW",
        dtype="float32",
        shape=shape,
        band_order=bands,
    )


def _parse_output_config(raw: Any) -> OutputConfig:
    mapping = _require_dict(raw, context="config.output")
    _require_exact_keys(mapping, {"name", "dtype", "shape"}, context="config.output")

    name = _require_non_empty_str(mapping["name"], context="config.output.name")
    dtype = mapping["dtype"]
    if dtype != "float32":
        raise ConfigError(f"config.output.dtype must be 'float32', got {dtype!r}")

    raw_shape = mapping["shape"]
    if not isinstance(raw_shape, list) or not raw_shape:
        raise ConfigError("config.output.shape must be a non-empty list of positive integers")
    shape = tuple(
        _require_positive_int(dim, context=f"config.output.shape[{idx}]")
        for idx, dim in enumerate(raw_shape)
    )

    return OutputConfig(name=name, dtype="float32", shape=shape)


def parse_config(data: Any) -> InferenceConfig:
    """Validate an already-decoded JSON object into an InferenceConfig."""
    root = _require_dict(data, context="config")
    _require_exact_keys(root, {"schema_version", "input", "output"}, context="config")

    schema_version = root["schema_version"]
    if schema_version != SUPPORTED_SCHEMA_VERSION:
        raise ConfigError(
            f"Unsupported config.schema_version {schema_version!r}; "
            f"expected {SUPPORTED_SCHEMA_VERSION!r}"
        )

    input_cfg = _parse_input_config(root["input"])
    output_cfg = _parse_output_config(root["output"])
    if input_cfg.name == output_cfg.name:
        raise ConfigError(
            f"config.input.name and config.output.name must differ, got {input_cfg.name!r}"
        )

    return InferenceConfig(
        schema_version=SUPPORTED_SCHEMA_VERSION,
        input=input_cfg,
        output=output_cfg,
    )


def load_config(path: str | Path) -> InferenceConfig:
    """Load and strictly validate a JSON configuration file."""
    path_str = str(path)
    if "://" in path_str:
        raise ConfigError(f"Remote config URIs are forbidden: {path_str}")
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise ConfigError(f"Config file does not exist: {cfg_path}")
    if not cfg_path.is_file():
        raise ConfigError(f"Config path is not a regular file: {cfg_path}")

    try:
        raw_text = cfg_path.read_text(encoding="utf-8")
        decoded = json.loads(raw_text, parse_constant=_reject_json_constant)
    except ConfigError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Failed to parse config JSON {cfg_path}: {exc}") from exc

    return parse_config(decoded)
