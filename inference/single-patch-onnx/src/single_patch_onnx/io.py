"""Local file validation, SHA-256 verification, CHW .npy loading, and atomic JSON writes."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from single_patch_onnx.config import InputConfig
from single_patch_onnx.errors import (
    ChecksumMismatchError,
    InputValidationError,
    OutputError,
    OutputExistsError,
    SinglePatchError,
)

_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
_ALLOWED_NUMERIC_KINDS = frozenset({"i", "u", "f"})


def validate_local_file(
    path: str | Path,
    *,
    label: str,
    error_type: type[SinglePatchError],
) -> Path:
    """Ensure a path refers to an existing local regular file, rejecting URIs."""
    raw = str(path)
    if "://" in raw:
        raise error_type(f"Remote {label} URIs are forbidden; expected local file path: {raw}")
    resolved = Path(path)
    if not resolved.exists():
        raise error_type(f"{label.capitalize()} file does not exist: {resolved}")
    if not resolved.is_file():
        raise error_type(f"{label.capitalize()} path is not a regular file: {resolved}")
    return resolved


def normalize_sha256(digest: str) -> str:
    """Validate and normalize a 64-character hexadecimal SHA-256 digest."""
    if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
        raise ChecksumMismatchError("Expected --sha256 to be a 64-character hexadecimal digest")
    return digest.lower()


def verify_model_sha256(model_path: str | Path, expected_sha256: str) -> str:
    """Return the normalized digest after verifying the local model."""
    return load_verified_model(model_path, expected_sha256)[1]


def load_verified_model(model_path: str | Path, expected_sha256: str) -> tuple[bytes, str]:
    """Return the exact bytes verified for inference and their digest."""
    expected = normalize_sha256(expected_sha256)
    local_model = validate_local_file(
        model_path,
        label="model",
        error_type=ChecksumMismatchError,
    )
    try:
        model_bytes = local_model.read_bytes()
    except OSError as exc:
        raise ChecksumMismatchError(
            f"Failed to read model bytes from {local_model}: {exc}"
        ) from exc
    actual = hashlib.sha256(model_bytes).hexdigest()
    if not hmac.compare_digest(actual, expected):
        raise ChecksumMismatchError(
            f"SHA-256 mismatch for {local_model}: expected {expected}, got {actual}"
        )
    return model_bytes, actual


def protect_sources(target: Path, *sources: str | Path) -> None:
    """Reject output paths that refer to a source, including filesystem aliases."""
    try:
        resolved = target.resolve()
        if resolved.exists() and any(resolved.samefile(source) for source in sources):
            raise OutputError(f"Output must be separate from model, config and input: {target}")
    except (OSError, RuntimeError) as exc:
        raise OutputError(f"Cannot check output path {target}: {exc}") from exc


def load_chw_patch(patch_path: str | Path, input_config: InputConfig) -> npt.NDArray[np.float32]:
    """Load one numeric CHW .npy patch without pickle and expand to float32 NCHW."""
    local_patch = validate_local_file(
        patch_path,
        label="input",
        error_type=InputValidationError,
    )

    try:
        loaded: Any = np.load(local_patch, allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise InputValidationError(f"Failed to load .npy patch {local_patch}: {exc}") from exc

    if not isinstance(loaded, np.ndarray):
        if hasattr(loaded, "close"):
            loaded.close()
        raise InputValidationError(
            f"Input file {local_patch} must contain a single .npy ndarray, "
            f"got {type(loaded).__name__}"
        )

    if loaded.dtype.kind not in _ALLOWED_NUMERIC_KINDS:
        raise InputValidationError(
            f"Input patch dtype must be numeric (int, uint, or float), got {loaded.dtype!r}"
        )

    expected_chw = input_config.chw_shape
    if loaded.ndim != 3:
        raise InputValidationError(
            f"Input patch must be rank-3 CHW with shape {expected_chw}, "
            f"got rank-{loaded.ndim} shape {loaded.shape}"
        )
    if loaded.shape != expected_chw:
        raise InputValidationError(
            f"Input patch shape mismatch: expected CHW {expected_chw}, got {loaded.shape}"
        )

    if not bool(np.isfinite(loaded).all()):
        non_finite = int(np.size(loaded) - np.count_nonzero(np.isfinite(loaded)))
        raise InputValidationError(
            f"Input patch contains {non_finite} non-finite value(s) (NaN or Inf)"
        )

    with np.errstate(over="ignore"):
        nchw: npt.NDArray[np.float32] = np.ascontiguousarray(loaded, dtype=np.float32)[
            np.newaxis, ...
        ]
    if not bool(np.isfinite(nchw).all()):
        raise InputValidationError(
            "Input patch overflows float32 finite range upon conversion to float32"
        )
    return nchw


def check_output_writable(output_path: str | Path, *, overwrite: bool) -> Path:
    """Validate output destination before inference or writing."""
    raw = str(output_path)
    if "://" in raw:
        raise OutputError(f"Remote output URIs are forbidden: {raw}")
    target = Path(output_path)
    if target.exists() and target.is_dir():
        raise OutputError(f"Output path is an existing directory: {target}")
    if not overwrite and (target.exists() or target.is_symlink()):
        raise OutputExistsError(
            f"Refusing to overwrite existing output file {target}; pass --overwrite to replace"
        )
    return target


def atomic_write_json(
    output_path: str | Path,
    payload: dict[str, Any],
    *,
    overwrite: bool = False,
) -> None:
    """Write strict JSON (allow_nan=False) atomically, protecting against overwrites."""
    target = check_output_writable(output_path, overwrite=overwrite)
    try:
        serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise OutputError(f"Failed to serialize strict JSON output: {exc}") from exc

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OutputError(f"Failed to create output directory {target.parent}: {exc}") from exc

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())

        if overwrite:
            os.replace(tmp_path, target)
            tmp_path = None
        else:
            try:
                os.link(tmp_path, target)
            except FileExistsError as exc:
                raise OutputExistsError(
                    f"Refusing to overwrite existing output file {target}; "
                    "pass --overwrite to replace"
                ) from exc
            else:
                tmp_path.unlink(missing_ok=True)
                tmp_path = None
    except OutputError:
        raise
    except OSError as exc:
        raise OutputError(f"Failed to write output file {target}: {exc}") from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
