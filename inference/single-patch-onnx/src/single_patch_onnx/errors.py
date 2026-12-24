"""Explicit error hierarchy and process exit codes for single-patch ONNX inference."""

from __future__ import annotations

from enum import IntEnum


class ExitCode(IntEnum):
    """Deterministic CLI exit codes mapped to validation and execution stages."""

    SUCCESS = 0
    CONFIG_ERROR = 2
    INPUT_ERROR = 3
    CHECKSUM_ERROR = 4
    SIGNATURE_ERROR = 5
    OUTPUT_ERROR = 6


class SinglePatchError(Exception):
    """Base exception carrying a deterministic CLI exit code."""

    exit_code: ExitCode = ExitCode.CONFIG_ERROR

    def __init__(self, message: str) -> None:
        super().__init__(message)


class ConfigError(SinglePatchError):
    """Raised when configuration JSON or CLI options fail strict schema checks."""

    exit_code = ExitCode.CONFIG_ERROR


class InputValidationError(SinglePatchError):
    """Raised when the CHW .npy patch is missing, unreadable, or violates contract."""

    exit_code = ExitCode.INPUT_ERROR


class ChecksumMismatchError(SinglePatchError):
    """Raised when model SHA-256 verification fails before session creation."""

    exit_code = ExitCode.CHECKSUM_ERROR


class SignatureMismatchError(SinglePatchError):
    """Raised when ONNX model session creation or I/O signature checks fail."""

    exit_code = ExitCode.SIGNATURE_ERROR


class OutputError(SinglePatchError):
    """Raised when inference outputs are invalid or JSON output cannot be written."""

    exit_code = ExitCode.OUTPUT_ERROR


class OutputExistsError(OutputError):
    """Raised when the output file already exists and --overwrite was not provided."""

    exit_code = ExitCode.OUTPUT_ERROR
