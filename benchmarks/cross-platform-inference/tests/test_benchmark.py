import json
import sys
from pathlib import Path

import benchmark
import hardware
import psutil
import pytest
import yaml
from benchmark import Config, run
from metrics import summarize
from pydantic import ValidationError

from eo_models.core import BenchmarkMetadata
from eo_models.core.artifacts import verify_artifact

ROOT = Path(__file__).resolve().parents[1]


def config(**kwargs: object) -> Config:
    return Config.model_validate(
        yaml.safe_load((ROOT / "config.yaml").read_text()) | dict(iterations=3, warmups=0) | kwargs
    )


def test_statistics() -> None:
    assert summarize(list(range(20, 0, -1)), 2) == dict(
        mean_latency_ms=10.5,
        median_latency_ms=10.5,
        p95_latency_ms=19,
        throughput_samples_per_second=2000 / 10.5,
    )
    for timings in ([], [0.0], [-1.0], [float("nan")]):
        with pytest.raises(ValueError):
            summarize(timings, 1)


@pytest.mark.parametrize(
    "key,value",
    [
        ("height", -1),
        ("width", 0),
        ("layout", "CHW"),
        ("iterations", 0),
        ("batch", 0),
        ("threads", True),
        ("warmups", -1),
        ("provider", "CUDA"),
    ],
)
def test_invalid(key: str, value: object) -> None:
    with pytest.raises(ValidationError):
        config(**{key: value})


@pytest.mark.parametrize("layout,arch", [("NCHW", "aarch64"), ("NHWC", "x86_64")])
def test_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str, arch: str
) -> None:
    directory = tmp_path / "result"
    monkeypatch.setattr(
        benchmark,
        "inventory",
        lambda: dict(
            cpu_architecture=arch,
            cpu_model="fixture",
            operating_system="Linux",
            available_memory_bytes=None,
        ),
    )
    c = config(layout=layout, batch=2, width=5, height=7)
    r = run(c, directory)
    assert r.input_shape == ([2, 3, 7, 5] if layout == "NCHW" else [2, 7, 5, 3])
    assert r.cpu_architecture == arch
    assert r.energy is None and r.accelerator_memory_bytes is None and r.mean_power_watts is None
    verify_artifact(directory / "sigmoid.onnx", r.artifact_sha256)
    raw = json.loads((directory / "raw.json").read_text())
    assert len(raw["latency_ms"]) == 3 and raw["session_load_ms"] >= 0
    assert raw["host_to_device_ms"] is raw["device_to_host_ms"] is None
    assert r.mean_latency_ms == summarize(raw["latency_ms"], 2)["mean_latency_ms"]
    assert BenchmarkMetadata.model_validate_json((directory / "benchmark.json").read_bytes()) == r
    with pytest.raises(FileExistsError):
        run(c, directory)


def test_missing_counters(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable() -> None:
        raise OSError

    monkeypatch.setattr(psutil, "cpu_freq", unavailable, raising=False)
    assert hardware.inventory()["clock_mhz"] is None
    assert hardware.ProcessSample().utilization(None) is None


def test_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = tmp_path / "result"
    host = hardware.inventory()
    monkeypatch.setattr(benchmark, "inventory", lambda: host)
    host["clock_mhz"] = float("nan")
    with pytest.raises(ValueError, match="JSON"):
        run(config(), directory)
    host["cpu_model"] = ""
    with pytest.raises(ValidationError):
        run(config(), directory)
    original = benchmark.generate
    monkeypatch.setattr(benchmark, "generate", lambda c, p: original(config(batch=2), p))
    with pytest.raises(ValueError, match="input mismatch"):
        run(config(), directory)
    assert not list(tmp_path.iterdir())


def test_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "bad.json"
    monkeypatch.setattr(sys, "argv", ["benchmark", "compare", str(path)])
    with pytest.raises(FileNotFoundError):
        benchmark.main()
    path.write_text("{}")
    with pytest.raises(ValidationError):
        benchmark.main()
    monkeypatch.setattr(
        sys, "argv", ["benchmark", "compare", str(ROOT / "results/m3/benchmark.json")]
    )
    benchmark.main()
    assert "apple-m3" in capsys.readouterr().out
