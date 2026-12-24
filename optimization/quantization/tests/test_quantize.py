import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
import quantize as q

from eo_models.core import BenchmarkMetadata
from eo_models.core.artifacts import verify_artifact


def test_pipeline(tmp_path: Path) -> None:
    cmd = [sys.executable, q.__file__, "--out", str(tmp_path)]
    subprocess.run([*cmd, "optimize"], check=True)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["calibration_seed"] != config["evaluation_seed"]
    assert any(n.op_type == "QuantizeLinear" for n in onnx.load(tmp_path / "int8.onnx").graph.node)
    for stage in ("evaluate", "benchmark"):
        lines = subprocess.check_output([*cmd, stage], text=True).splitlines()
        assert len(lines) == 3
        for line in lines:
            report = json.loads(line)
            assert report["synthetic_accuracy"] > 0.9
            assert report["agreement"] > 0.97
            assert report["real_eo_accuracy"] is None
    for name in q.TOL:
        record = BenchmarkMetadata.model_validate_json((tmp_path / f"{name}.json").read_bytes())
        assert record.precision == name and record.energy is None
        verify_artifact(tmp_path / f"{name}.onnx", record.artifact_sha256)
    (tmp_path / "int8.onnx").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        q.compare(tmp_path, "int8", False)
    config["evaluation_seed"] = config["calibration_seed"]
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Overlapping"):
        q.compare(tmp_path, "float32", False)


def test_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(FileNotFoundError):
        q.compare(tmp_path, "float32", False)
    (tmp_path / "config.json").write_text("{")
    with pytest.raises(json.JSONDecodeError):
        q.compare(tmp_path, "float32", False)
    monkeypatch.setattr("onnxruntime.get_available_providers", lambda: [])
    with pytest.raises(RuntimeError, match="float16"):
        q.session(tmp_path / "float16.onnx")
    ref = np.array([[0.5, 0.5]], dtype=np.float32)
    for p in ([np.nan, 0], [-1, 2], [0, 0], [0.6, 0.4], [1]):
        with pytest.raises((ValueError, AssertionError)):
            q.validate(np.array([p], dtype=np.float32), ref, 0.01)


def test_input_contract(tmp_path: Path) -> None:
    path = tmp_path / "float32.onnx"
    onnx.save(q.model(q.weights(10), False), path)
    runtime = q.session(path)
    from onnxruntime.capi.onnxruntime_pybind11_state import InvalidArgument  # type: ignore[import-untyped]

    for x in (np.zeros((1, 16, 16, 2), dtype=np.float32), np.zeros(q.SHAPE, dtype=np.float64)):
        with pytest.raises(InvalidArgument):
            runtime.run(None, {"x": x})
