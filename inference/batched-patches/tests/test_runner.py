import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
import pytest
from examples.generate import generate
from runner import Config, Stats, probabilities, run

from eo_models.core.artifacts import sha256_file


@pytest.fixture
def root(tmp_path: Path) -> Path:
    directory = tmp_path / "fixture"
    generate(directory)
    (directory / "config.json").write_bytes(
        (Path(__file__).resolve().parents[1] / "config.json").read_bytes()
    )
    return directory


def execute(root: Path, digest: str | None = None, output: str = "out.jsonl") -> Stats:
    model = root / "classifier.onnx"
    return run(
        root / "manifest.jsonl",
        model,
        digest or sha256_file(model),
        root / "config.json",
        root / output,
    )


@pytest.mark.parametrize("size", [1, 2, 5, 8])
def test_serial_parity(root: Path, size: int) -> None:
    config = root / "config.json"
    config.write_text(
        json.dumps(json.loads(config.read_text()) | dict(batch_size=size, scale=0.5, offset=0.25))
    )
    stats = execute(root)
    assert stats.processed == 5 and stats.failures == 0 and stats.elapsed_seconds > 0
    assert stats.peak_buffered_patches == min(size, 5)
    assert stats.batches == (5 + size - 1) // size
    model = root / "classifier.onnx"
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    rows = [json.loads(line) for line in (root / "out.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == [f"patch-{i}" for i in range(5)]
    for i, row in enumerate(rows):
        patch = np.load(root / f"{i}.npy") * 0.5 + 0.25
        logits = session.run(None, {"patch": patch[None]})[0][0]
        expected = np.exp(logits) / np.exp(logits).sum()
        np.testing.assert_allclose(row["probabilities"], expected, rtol=1e-6)
        assert row["label"] == ["low", "high"][int(expected.argmax())]
        assert row["config_sha256"] == sha256_file(config)
        assert row["model_sha256"] == sha256_file(model)


@pytest.mark.parametrize(
    "bad",
    [
        "duplicate",
        "missing",
        "absolute",
        "traversal",
        "symlink",
        "blank",
        "malformed",
        "version",
        "dtype",
        "shape",
        "nan",
        "nodata",
        "corrupt",
    ],
)
def test_late_failure(root: Path, bad: str, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = root / "manifest.jsonl"
    lines = manifest.read_text().splitlines()
    row = json.loads(lines[-1])
    path = root / "4.npy"
    if bad == "duplicate":
        row["id"] = "patch-0"
    elif bad == "missing":
        row["path"] = "missing.npy"
    elif bad == "absolute":
        row["path"] = str(path)
    elif bad == "traversal":
        row["path"] = "../fixture/4.npy"
    elif bad == "symlink":
        outside = path.rename(root.parent / "outside.npy")
        path.symlink_to(outside)
    elif bad == "version":
        row["version"] = 2
    elif bad == "corrupt":
        path.write_bytes(b"bad")
    elif bad in ("dtype", "shape", "nan", "nodata"):
        np.save(
            path,
            np.full(
                (4, 4, 3) if bad == "shape" else (3, 4, 4),
                {"nan": np.nan, "nodata": -9999}.get(bad, 0),
                dtype=np.float64 if bad == "dtype" else np.float32,
            ),
        )
    lines[-1] = {"blank": "", "malformed": "{"}.get(bad, json.dumps(row))
    manifest.write_text("\n".join(lines) + "\n")
    before = set(root.iterdir())
    with pytest.raises(ValueError, match="line 5"):
        execute(root)
    assert set(root.iterdir()) == before
    stats = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert stats["failures"] == 1 and stats["processed"] == 4


def test_collision_and_digest(root: Path) -> None:
    model = root / "classifier.onnx"
    before = model.read_bytes()
    with pytest.raises(FileExistsError):
        execute(root, output=model.name)
    assert model.read_bytes() == before
    with pytest.raises(ValueError, match="SHA-256"):
        execute(root, "0" * 64)
    assert not (root / "out.jsonl").exists()


def test_fixed_batch(root: Path) -> None:
    path = root / "classifier.onnx"
    model = onnx.load(path)
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 2
    onnx.save(model, path)
    with pytest.raises(ValueError, match="dynamic batch"):
        execute(root)


@pytest.mark.parametrize(
    "change",
    [
        dict(shape=[3, 5, 4]),
        dict(classes=["a", "b", "c"]),
        dict(batch_size=0),
        dict(bands=["a", "a", "b"]),
        dict(output="probabilities"),
    ],
)
def test_bad_contract(root: Path, change: dict[str, object]) -> None:
    path = root / "config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(ValueError):
        execute(root)
    assert not (root / "out.jsonl").exists()


def test_probabilities(root: Path) -> None:
    c = Config.model_validate_json((root / "config.json").read_bytes())
    c.output = "probabilities"
    valid = np.array([[0.7, 0.3]], dtype=np.float32)
    assert probabilities(valid, 1, c) is valid
    for invalid in (valid * 0.5, valid * np.nan, valid.T):
        with pytest.raises(ValueError):
            probabilities(invalid, 1, c)


def test_loading_interleaves_with_inference(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import runner

    events: list[str] = []
    load = runner.load_patch
    infer = ort.InferenceSession.run

    def observe_load(directory: Path, row: runner.Row, c: Config, target: runner.Array) -> None:
        events.append(row.id)
        load(directory, row, c, target)

    def observe_call(
        session: ort.InferenceSession, names: None, feed: dict[str, runner.Array]
    ) -> object:
        events.append(f"run-{len(feed['patch'])}")
        return infer(session, names, feed)

    monkeypatch.setattr(runner, "load_patch", observe_load)
    monkeypatch.setattr(ort.InferenceSession, "run", observe_call)
    execute(root)
    assert events == [
        "patch-0",
        "patch-1",
        "run-2",
        "patch-2",
        "patch-3",
        "run-2",
        "patch-4",
        "run-1",
    ]


def test_cli(root: Path) -> None:
    import subprocess
    import sys

    model = root / "classifier.onnx"
    args = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "runner.py"),
        "--manifest",
        str(root / "manifest.jsonl"),
        "--model",
        str(model),
        "--sha256",
        sha256_file(model),
        "--config",
        str(root / "config.json"),
        "--output",
        str(root / "out.jsonl"),
    ]
    subprocess.run(args, check=True)
    results = (root / "out.jsonl").read_bytes()
    assert [json.loads(line)["label"] for line in results.splitlines()] == [
        "low",
        "high",
        "low",
        "high",
        "high",
    ]
    assert subprocess.run(args).returncode == 1
    assert (root / "out.jsonl").read_bytes() == results
