"""Tests for CPU ONNX inference runner, pre-session checksum gate, and signature checks."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import onnxruntime as ort
import pytest
from conftest import (
    EXPECTED_OUTPUT_PATH,
    FixtureBundle,
    load_example_config_dict,
    write_onnx_model,
)
from onnx import TensorProto

from single_patch_onnx.errors import (
    ChecksumMismatchError,
    OutputError,
    OutputExistsError,
    SignatureMismatchError,
)
from single_patch_onnx.runner import CPU_PROVIDER, run_inference


def test_run_inference_cpu_end_to_end(tmp_path: Path, valid_bundle: FixtureBundle) -> None:
    out_path = tmp_path / "output.json"
    result = run_inference(
        model_path=valid_bundle.model_path,
        expected_sha256=valid_bundle.sha256,
        config_path=valid_bundle.config_path,
        input_path=valid_bundle.patch_path,
        output_path=out_path,
    )

    assert out_path.exists()
    written = json.loads(out_path.read_text(encoding="utf-8"))
    expected = json.loads(EXPECTED_OUTPUT_PATH.read_text(encoding="utf-8"))

    assert written == result
    assert written["provider"] == CPU_PROVIDER
    assert written["model_sha256"] == valid_bundle.sha256
    assert written["effective_input_config"] == expected["effective_input_config"]
    assert written["output"] == expected["output"]
    # Verify raw logits are returned without softmax normalization.
    assert written["output"]["values"] == [[-0.4375, 1.125]]


def test_checksum_mismatch_aborts_before_inference_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, valid_bundle: FixtureBundle
) -> None:
    session_calls = 0

    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        nonlocal session_calls
        session_calls += 1
        raise AssertionError("onnxruntime.InferenceSession must not be constructed")

    monkeypatch.setattr(ort, "InferenceSession", fail_if_called)

    bad_sha = ("f" if valid_bundle.sha256[0] != "f" else "0") + valid_bundle.sha256[1:]
    out_path = tmp_path / "should_not_exist.json"
    with pytest.raises(ChecksumMismatchError):
        run_inference(
            model_path=valid_bundle.model_path,
            expected_sha256=bad_sha,
            config_path=valid_bundle.config_path,
            input_path=valid_bundle.patch_path,
            output_path=out_path,
        )
    assert session_calls == 0
    assert not out_path.exists()


def test_cpu_session_uses_verified_bytes_even_if_model_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, valid_bundle: FixtureBundle
) -> None:
    captured_providers: list[list[str] | None] = []
    real_session_cls = ort.InferenceSession

    def spy_session(path_or_bytes: Any, *args: Any, **kwargs: Any) -> Any:
        valid_bundle.model_path.write_bytes(b"replaced after verification")
        assert isinstance(path_or_bytes, bytes)
        assert hashlib.sha256(path_or_bytes).hexdigest() == valid_bundle.sha256
        captured_providers.append(kwargs.get("providers"))
        return real_session_cls(path_or_bytes, *args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", spy_session)
    run_inference(
        model_path=valid_bundle.model_path,
        expected_sha256=valid_bundle.sha256,
        config_path=valid_bundle.config_path,
        input_path=valid_bundle.patch_path,
        output_path=tmp_path / "out.json",
    )
    assert captured_providers == [[CPU_PROVIDER]]


@pytest.mark.parametrize(
    ("model_kwargs", "match"),
    [
        ({"input_name": "wrong_in"}, "input name mismatch"),
        ({"output_name": "wrong_out"}, "output name mismatch"),
        ({"input_elem_type": TensorProto.FLOAT16}, "input dtype mismatch"),
        ({"input_elem_type": TensorProto.DOUBLE}, "input dtype mismatch"),
        ({"output_elem_type": TensorProto.DOUBLE}, "output dtype mismatch"),
        ({"output_elem_type": TensorProto.INT64}, "output dtype mismatch"),
        ({"input_shape": [1, 3, 8, 8]}, "shape mismatch"),
        ({"input_shape": ["batch", 3, 4, 4]}, "dynamic/symbolic"),
        ({"output_shape": [1, 3]}, "shape mismatch"),
        ({"output_shape": [1, None], "dynamic_output_op": True}, "dynamic/symbolic"),
        ({"extra_input": True}, "exactly 1 input tensor"),
        ({"extra_output": True}, "exactly 1 output tensor"),
    ],
)
def test_model_signature_mismatches(
    tmp_path: Path,
    valid_bundle: FixtureBundle,
    model_kwargs: dict[str, Any],
    match: str,
) -> None:
    bad_model, bad_sha = write_onnx_model(tmp_path / "bad_sig.onnx", **model_kwargs)
    with pytest.raises(SignatureMismatchError, match=match):
        run_inference(
            model_path=bad_model,
            expected_sha256=bad_sha,
            config_path=valid_bundle.config_path,
            input_path=valid_bundle.patch_path,
            output_path=tmp_path / "out.json",
        )


def test_corrupt_onnx_with_matching_sha_fails_cleanly(
    tmp_path: Path, valid_bundle: FixtureBundle
) -> None:
    corrupt_model = tmp_path / "corrupt.onnx"
    raw = b"not-valid-onnx-protobuf"
    corrupt_model.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    with pytest.raises(SignatureMismatchError):
        run_inference(
            model_path=corrupt_model,
            expected_sha256=sha,
            config_path=valid_bundle.config_path,
            input_path=valid_bundle.patch_path,
            output_path=tmp_path / "out.json",
        )


def test_nan_runtime_output_rejected(tmp_path: Path, valid_bundle: FixtureBundle) -> None:
    nan_model, nan_sha = write_onnx_model(tmp_path / "nan_model.onnx", produce_nan=True)
    out_path = tmp_path / "nan_out.json"
    with pytest.raises(OutputError, match="non-finite"):
        run_inference(
            model_path=nan_model,
            expected_sha256=nan_sha,
            config_path=valid_bundle.config_path,
            input_path=valid_bundle.patch_path,
            output_path=out_path,
        )
    assert not out_path.exists()


def test_overwrite_protection_in_runner(tmp_path: Path, valid_bundle: FixtureBundle) -> None:
    out_path = tmp_path / "existing.json"
    out_path.write_text('{"sentinel": true}\n', encoding="utf-8")

    with pytest.raises(OutputExistsError):
        run_inference(
            model_path=valid_bundle.model_path,
            expected_sha256=valid_bundle.sha256,
            config_path=valid_bundle.config_path,
            input_path=valid_bundle.patch_path,
            output_path=out_path,
            overwrite=False,
        )
    assert json.loads(out_path.read_text(encoding="utf-8")) == {"sentinel": True}

    run_inference(
        model_path=valid_bundle.model_path,
        expected_sha256=valid_bundle.sha256,
        config_path=valid_bundle.config_path,
        input_path=valid_bundle.patch_path,
        output_path=out_path,
        overwrite=True,
    )
    assert json.loads(out_path.read_text(encoding="utf-8"))["output"]["values"] == [
        [-0.4375, 1.125]
    ]


def test_config_shape_mismatch_against_model(tmp_path: Path, valid_bundle: FixtureBundle) -> None:
    cfg = copy.deepcopy(load_example_config_dict())
    cfg["output"]["shape"] = [1, 4]
    cfg_path = tmp_path / "mismatch_cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(SignatureMismatchError):
        run_inference(
            model_path=valid_bundle.model_path,
            expected_sha256=valid_bundle.sha256,
            config_path=cfg_path,
            input_path=valid_bundle.patch_path,
            output_path=tmp_path / "out.json",
        )


def test_runtime_does_not_import_onnx_or_training_packages() -> None:
    code = (
        "import sys, single_patch_onnx; "
        "forbidden = [m for m in ('onnx', 'torch', 'tensorflow', 'eo_models') "
        "if m in sys.modules]; "
        "assert not forbidden, forbidden"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
