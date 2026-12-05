"""Validated single-patch CPU ONNX inference package."""

from __future__ import annotations

from single_patch_onnx.config import (
    InferenceConfig,
    InputConfig,
    OutputConfig,
    load_config,
    parse_config,
)
from single_patch_onnx.errors import (
    ChecksumMismatchError,
    ConfigError,
    ExitCode,
    InputValidationError,
    OutputError,
    OutputExistsError,
    SignatureMismatchError,
    SinglePatchError,
)
from single_patch_onnx.io import load_chw_patch, verify_model_sha256
from single_patch_onnx.runner import CPU_PROVIDER, run_inference, validate_session_signature

__all__ = [
    "CPU_PROVIDER",
    "ChecksumMismatchError",
    "ConfigError",
    "ExitCode",
    "InferenceConfig",
    "InputConfig",
    "InputValidationError",
    "OutputConfig",
    "OutputError",
    "OutputExistsError",
    "SignatureMismatchError",
    "SinglePatchError",
    "load_chw_patch",
    "load_config",
    "parse_config",
    "run_inference",
    "validate_session_signature",
    "verify_model_sha256",
]
