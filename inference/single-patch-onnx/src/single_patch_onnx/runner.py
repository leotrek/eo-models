"""CPU-only ONNX Runtime session validation and single-patch inference runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from single_patch_onnx.config import InferenceConfig, load_config
from single_patch_onnx.errors import OutputError, SignatureMismatchError
from single_patch_onnx.io import (
    atomic_write_json,
    check_output_writable,
    load_chw_patch,
    validate_local_file,
    verify_model_sha256,
)

CPU_PROVIDER = "CPUExecutionProvider"
_ONNX_DTYPE_MAP: dict[str, str] = {
    "float32": "tensor(float)",
}


def _validate_fixed_shape(
    actual_shape: Any,
    expected_shape: tuple[int, ...],
    *,
    label: str,
) -> None:
    if not isinstance(actual_shape, (list, tuple)):
        raise SignatureMismatchError(
            f"ONNX {label} shape {actual_shape!r} is invalid; expected {list(expected_shape)}"
        )
    if len(actual_shape) != len(expected_shape):
        raise SignatureMismatchError(
            f"ONNX {label} rank mismatch: expected {list(expected_shape)}, got {list(actual_shape)}"
        )
    for idx, (actual_dim, expected_dim) in enumerate(
        zip(actual_shape, expected_shape, strict=True)
    ):
        if isinstance(actual_dim, bool) or not isinstance(actual_dim, int):
            raise SignatureMismatchError(
                f"ONNX {label} dimension {idx} must be fixed integer {expected_dim}, "
                f"got dynamic/symbolic {actual_dim!r}"
            )
        if actual_dim != expected_dim:
            raise SignatureMismatchError(
                f"ONNX {label} shape mismatch at axis {idx}: "
                f"expected {list(expected_shape)}, got {list(actual_shape)}"
            )


def validate_session_signature(session: Any, config: InferenceConfig) -> None:
    """Verify ONNX Runtime session provider and strict single-input/single-output contract."""
    providers = list(session.get_providers())
    if CPU_PROVIDER not in providers:
        raise SignatureMismatchError(
            f"Required provider {CPU_PROVIDER!r} is unavailable; active providers: {providers}"
        )

    inputs = list(session.get_inputs())
    if len(inputs) != 1:
        raise SignatureMismatchError(
            f"Model must define exactly 1 input tensor, found {len(inputs)}"
        )
    model_input = inputs[0]
    if model_input.name != config.input.name:
        raise SignatureMismatchError(
            f"ONNX input name mismatch: expected {config.input.name!r}, got {model_input.name!r}"
        )
    expected_in_type = _ONNX_DTYPE_MAP[config.input.dtype]
    if model_input.type != expected_in_type:
        raise SignatureMismatchError(
            f"ONNX input dtype mismatch for {model_input.name!r}: "
            f"expected {expected_in_type!r}, got {model_input.type!r}"
        )
    _validate_fixed_shape(
        model_input.shape,
        config.input.shape,
        label=f"input {model_input.name!r}",
    )

    outputs = list(session.get_outputs())
    if len(outputs) != 1:
        raise SignatureMismatchError(
            f"Model must define exactly 1 output tensor, found {len(outputs)}"
        )
    model_output = outputs[0]
    if model_output.name != config.output.name:
        raise SignatureMismatchError(
            f"ONNX output name mismatch: expected {config.output.name!r}, got {model_output.name!r}"
        )
    expected_out_type = _ONNX_DTYPE_MAP[config.output.dtype]
    if model_output.type != expected_out_type:
        raise SignatureMismatchError(
            f"ONNX output dtype mismatch for {model_output.name!r}: "
            f"expected {expected_out_type!r}, got {model_output.type!r}"
        )
    _validate_fixed_shape(
        model_output.shape,
        config.output.shape,
        label=f"output {model_output.name!r}",
    )


def run_inference(
    *,
    model_path: str | Path,
    expected_sha256: str,
    config_path: str | Path,
    input_path: str | Path,
    output_path: str | Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Validate checksum, patch, and ONNX signature, run CPU inference, and write strict JSON."""
    config = load_config(config_path)
    out_target = check_output_writable(output_path, overwrite=overwrite)
    verified_digest = verify_model_sha256(model_path, expected_sha256)
    local_model = validate_local_file(
        model_path,
        label="model",
        error_type=SignatureMismatchError,
    )
    nchw_patch = load_chw_patch(input_path, config.input)

    try:
        session = ort.InferenceSession(str(local_model), providers=[CPU_PROVIDER])
    except Exception as exc:
        raise SignatureMismatchError(
            f"Failed to create ONNX Runtime CPU session for {local_model}: {exc}"
        ) from exc

    validate_session_signature(session, config)

    try:
        raw_outputs = session.run([config.output.name], {config.input.name: nchw_patch})
    except Exception as exc:
        raise SignatureMismatchError(f"ONNX Runtime inference execution failed: {exc}") from exc

    if len(raw_outputs) != 1:
        raise OutputError(f"Expected 1 runtime output tensor, got {len(raw_outputs)}")

    out_array = raw_outputs[0]
    if not isinstance(out_array, np.ndarray):
        raise OutputError(f"Expected numpy.ndarray output, got {type(out_array).__name__}")
    if str(out_array.dtype) != config.output.dtype:
        raise OutputError(
            f"Runtime output dtype mismatch: expected {config.output.dtype!r}, "
            f"got {str(out_array.dtype)!r}"
        )
    if tuple(out_array.shape) != config.output.shape:
        raise OutputError(
            f"Runtime output shape mismatch: expected {list(config.output.shape)}, "
            f"got {list(out_array.shape)}"
        )
    if not bool(np.isfinite(out_array).all()):
        raise OutputError("Runtime output contains non-finite values (NaN or Inf)")

    payload: dict[str, Any] = {
        "schema_version": config.schema_version,
        "provider": CPU_PROVIDER,
        "model_sha256": verified_digest,
        "effective_input_config": config.input.to_dict(),
        "output": {
            "name": config.output.name,
            "shape": [int(dim) for dim in out_array.shape],
            "dtype": str(out_array.dtype),
            "values": out_array.tolist(),
        },
    }
    atomic_write_json(out_target, payload, overwrite=overwrite)
    return payload
