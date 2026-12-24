"""Tests for CHW .npy loading, SHA-256 verification, and atomic JSON output."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from conftest import EXAMPLE_CONFIG_PATH, make_valid_chw_patch

from single_patch_onnx.config import load_config
from single_patch_onnx.errors import (
    ChecksumMismatchError,
    InputValidationError,
    OutputError,
    OutputExistsError,
)
from single_patch_onnx.io import atomic_write_json, load_chw_patch, verify_model_sha256


def test_load_chw_patch_promotes_integer_and_adds_batch() -> None:
    cfg = load_config(EXAMPLE_CONFIG_PATH)
    patch = make_valid_chw_patch()
    # Exact float32 patch
    assert patch.shape == (3, 4, 4)
    assert cfg.input.chw_shape == (3, 4, 4)


def test_load_chw_patch_valid_float32_and_uint8(tmp_path: Path) -> None:
    cfg = load_config(EXAMPLE_CONFIG_PATH)

    f32_path = tmp_path / "f32.npy"
    np.save(f32_path, make_valid_chw_patch(), allow_pickle=False)
    nchw = load_chw_patch(f32_path, cfg.input)
    assert nchw.shape == (1, 3, 4, 4)
    assert nchw.dtype == np.float32
    assert nchw.flags["C_CONTIGUOUS"]

    u8_path = tmp_path / "u8.npy"
    np.save(u8_path, np.ones((3, 4, 4), dtype=np.uint8) * 5, allow_pickle=False)
    nchw_u8 = load_chw_patch(u8_path, cfg.input)
    assert nchw_u8.shape == (1, 3, 4, 4)
    assert nchw_u8.dtype == np.float32
    assert float(nchw_u8[0, 0, 0, 0]) == 5.0


@pytest.mark.parametrize(
    "bad_array",
    [
        np.zeros((4, 4), dtype=np.float32),
        np.zeros((1, 3, 4, 4), dtype=np.float32),
        np.zeros((3, 4, 5), dtype=np.float32),
        np.zeros((2, 4, 4), dtype=np.float32),
        np.ones((3, 4, 4), dtype=bool),
        np.full((3, 4, 4), "band", dtype="<U4"),
        np.zeros((3, 4, 4), dtype=np.complex64),
    ],
)
def test_load_chw_patch_rejects_wrong_rank_shape_or_non_numeric(
    tmp_path: Path, bad_array: np.ndarray
) -> None:
    cfg = load_config(EXAMPLE_CONFIG_PATH)
    path = tmp_path / "bad.npy"
    np.save(path, bad_array, allow_pickle=False)
    with pytest.raises(InputValidationError):
        load_chw_patch(path, cfg.input)


def test_load_chw_patch_rejects_nan_inf_and_float32_overflow(tmp_path: Path) -> None:
    cfg = load_config(EXAMPLE_CONFIG_PATH)

    nan_patch = make_valid_chw_patch()
    nan_patch[1, 2, 3] = np.nan
    nan_path = tmp_path / "nan.npy"
    np.save(nan_path, nan_patch, allow_pickle=False)
    with pytest.raises(InputValidationError, match="non-finite"):
        load_chw_patch(nan_path, cfg.input)

    inf_patch = make_valid_chw_patch()
    inf_patch[0, 0, 0] = np.inf
    inf_path = tmp_path / "inf.npy"
    np.save(inf_path, inf_patch, allow_pickle=False)
    with pytest.raises(InputValidationError, match="non-finite"):
        load_chw_patch(inf_path, cfg.input)

    overflow_patch = np.full((3, 4, 4), 1e300, dtype=np.float64)
    overflow_path = tmp_path / "overflow.npy"
    np.save(overflow_path, overflow_patch, allow_pickle=False)
    with pytest.raises(InputValidationError, match="overflows float32"):
        load_chw_patch(overflow_path, cfg.input)


def test_load_chw_patch_rejects_pickled_object_and_npz(tmp_path: Path) -> None:
    cfg = load_config(EXAMPLE_CONFIG_PATH)

    obj_arr = np.empty((3, 4, 4), dtype=object)
    obj_arr[:] = 1.0
    pickle_path = tmp_path / "pickled.npy"
    np.save(pickle_path, obj_arr, allow_pickle=True)
    with pytest.raises(InputValidationError):
        load_chw_patch(pickle_path, cfg.input)

    npz_path = tmp_path / "archive.npz"
    np.savez(npz_path, patch=make_valid_chw_patch())
    with pytest.raises(InputValidationError):
        load_chw_patch(npz_path, cfg.input)

    corrupt_path = tmp_path / "corrupt.npy"
    corrupt_path.write_bytes(b"not-a-numpy-file")
    with pytest.raises(InputValidationError):
        load_chw_patch(corrupt_path, cfg.input)


def test_verify_model_sha256_validation(tmp_path: Path) -> None:
    model_file = tmp_path / "dummy.onnx"
    model_file.write_bytes(b"onnx-payload")
    import hashlib

    digest = hashlib.sha256(b"onnx-payload").hexdigest()
    assert verify_model_sha256(model_file, digest.upper()) == digest.lower()

    wrong_digest = ("0" if digest[0] != "0" else "1") + digest[1:]
    with pytest.raises(ChecksumMismatchError, match="SHA-256 mismatch"):
        verify_model_sha256(model_file, wrong_digest)

    with pytest.raises(ChecksumMismatchError, match="64-character"):
        verify_model_sha256(model_file, "deadbeef")

    with pytest.raises(ChecksumMismatchError):
        verify_model_sha256(tmp_path / "missing.onnx", digest)


def test_atomic_write_json_overwrite_and_cleanup(tmp_path: Path) -> None:
    out_file = tmp_path / "nested" / "result.json"
    atomic_write_json(out_file, {"ok": True, "val": 1.5}, overwrite=False)
    assert json.loads(out_file.read_text(encoding="utf-8")) == {"ok": True, "val": 1.5}

    with pytest.raises(OutputExistsError):
        atomic_write_json(out_file, {"ok": False}, overwrite=False)
    assert json.loads(out_file.read_text(encoding="utf-8")) == {"ok": True, "val": 1.5}

    atomic_write_json(out_file, {"ok": False, "val": 2.0}, overwrite=True)
    assert json.loads(out_file.read_text(encoding="utf-8")) == {"ok": False, "val": 2.0}

    with pytest.raises(OutputError):
        atomic_write_json(tmp_path / "nan.json", {"bad": float("nan")}, overwrite=False)
    assert not (tmp_path / "nan.json").exists()
    leftover_tmps = list((tmp_path / "nested").glob("*.tmp"))
    assert leftover_tmps == []
