"""Generate and time a local, single-input CPU workload."""

import argparse
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Annotated, Literal

import numpy as np
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
import psutil
import yaml
from hardware import ProcessSample, inventory
from metrics import summarize
from onnx import TensorProto, helper
from pydantic import BaseModel, ConfigDict, Field

from eo_models.core import BenchmarkMetadata
from eo_models.core.artifacts import sha256_file

Positive = Annotated[int, Field(gt=0)]


class Config(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    hardware: Annotated[str, Field(pattern=r"^[a-zA-Z0-9._-]+$")]
    layout: Literal["NCHW", "NHWC"]
    height: Positive
    width: Positive
    batch: Positive
    threads: Positive
    warmups: Annotated[int, Field(ge=0)]
    iterations: Positive
    seed: Annotated[int, Field(ge=0)]
    provider: Literal["CPUExecutionProvider"]
    gpu: str | None = None
    power_mode: str | None = None
    thermal_state: str | None = None
    cpu_override: str | None = None

    @property
    def shape(self) -> list[int]:
        if self.layout == "NCHW":
            return [self.batch, 3, self.height, self.width]
        return [self.batch, self.height, self.width, 3]


def generate(config: Config, path: Path) -> None:
    def tensor(name: str) -> onnx.ValueInfoProto:
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, config.shape)

    graph = helper.make_graph(
        [helper.make_node("Sigmoid", ["rgb"], ["scores"])],
        "synthetic-" + config.layout,
        [tensor("rgb")],
        [tensor("scores")],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    path.write_bytes(model.SerializeToString())


def run(c: Config, directory: Path) -> BenchmarkMetadata:
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(directory)
    with TemporaryDirectory(dir=directory.parent) as temp:
        staging = Path(temp) / "run"
        record = _measure(c, staging)
        staging.rename(directory)
        return record


def _measure(c: Config, directory: Path) -> BenchmarkMetadata:
    data = np.random.default_rng(c.seed).random(c.shape, dtype=np.float32)
    feeds = {"rgb": data}
    directory.mkdir(parents=True, exist_ok=False)
    artifact = directory / "sigmoid.onnx"
    generate(c, artifact)
    digest = sha256_file(artifact)
    host = inventory()
    if c.provider not in ort.get_available_providers():
        raise RuntimeError("CPU provider unavailable")
    options = ort.SessionOptions()
    options.intra_op_num_threads = c.threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    timestamp = datetime.now(UTC)
    start = perf_counter_ns()
    session = ort.InferenceSession(str(artifact), sess_options=options, providers=[c.provider])
    load_ms = (perf_counter_ns() - start) / 1e6
    (arg,) = session.get_inputs()
    if (arg.name, arg.type, arg.shape) != ("rgb", "tensor(float)", c.shape):
        raise ValueError("model input mismatch")
    for _ in range(c.warmups):
        session.run(None, feeds)
    durations: list[float] = []
    output = []
    cores = psutil.cpu_count()
    sample = ProcessSample()
    for _ in range(c.iterations):
        start = perf_counter_ns()
        output = session.run(None, feeds)
        durations.append((perf_counter_ns() - start) / 1e6)
        sample.observe()
        if len(durations) < c.iterations:
            del output
    cpu = sample.utilization(cores)
    np.testing.assert_allclose(output[0], 1 / (1 + np.exp(-data)), rtol=1e-6)
    record = BenchmarkMetadata.model_validate(
        dict(
            schema_version="1.0",
            model_identifier="synthetic-rgb-sigmoid",
            model_version="1",
            artifact_sha256=digest,
            hardware_identifier=c.hardware,
            cpu_architecture=host["cpu_architecture"],
            cpu_model=c.cpu_override or host["cpu_model"],
            gpu=c.gpu,
            available_memory_bytes=host["available_memory_bytes"],
            operating_system=host["operating_system"],
            backend=c.provider,
            backend_version=ort.__version__,
            precision="float32",
            input_shape=c.shape,
            input_layout=c.layout,
            batch_size=c.batch,
            threads=dict(intra_op=c.threads, inter_op=1),
            warmup_iterations=c.warmups,
            measured_iterations=c.iterations,
            peak_process_memory_bytes=sample.peak or None,
            cpu_utilization_percent=cpu,
            timestamp=timestamp,
            methodology=f"Synthetic RGB seed {c.seed}. Synchronous CPU run, perf_counter_ns, "
            "nearest-rank P95. RSS before and after calls, process CPU / logical CPUs over loop. "
            f"Session load {load_ms} ms excluded. No transfers or power data. See raw.json.",
            **summarize(durations, c.batch),
        )
    )
    raw = dict(
        config=c.model_dump(),
        host=host,
        python=platform.python_version(),
        numpy=np.__version__,
        onnx=onnx.__version__,
        session_load_ms=load_ms,
        host_to_device_ms=None,
        device_to_host_ms=None,
        latency_ms=durations,
        artifact_sha256=digest,
    )
    (directory / "raw.json").write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n")
    (directory / "benchmark.json").write_text(record.model_dump_json(indent=2) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    bench = commands.add_parser("run")
    bench.add_argument("directory", type=Path)
    bench.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    for name in Config.model_fields:
        bench.add_argument(
            "--" + name.replace("_", "-"),
            type=int
            if name in {"height", "width", "batch", "threads", "iterations", "warmups", "seed"}
            else str,
        )
    commands.add_parser("compare").add_argument("records", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "run":
        settings = yaml.safe_load(args.config.read_text())
        if not isinstance(settings, dict):
            parser.error("expected a configuration mapping")
        settings.update(
            {k: v for k, v in vars(args).items() if k in Config.model_fields and v is not None}
        )
        print(run(Config.model_validate(settings), args.directory).model_dump_json(indent=2))
    else:
        print(
            "Descriptive only. Check workload, seed, host state and methodology before comparing."
        )
        print(
            "host\tbackend/version\tdigest\tlayout/shape\tthreads\twarmups/runs\t"
            "mean ms\tmedian ms\tp95 ms\tsamples/s"
        )
        for path in args.records:
            r = BenchmarkMetadata.model_validate_json(path.read_bytes())
            print(
                r.hardware_identifier,
                r.backend + "/" + r.backend_version,
                r.artifact_sha256,
                r.input_layout + str(r.input_shape),
                r.threads.intra_op,
                f"{r.warmup_iterations}/{r.measured_iterations}",
                r.mean_latency_ms,
                r.median_latency_ms,
                r.p95_latency_ms,
                r.throughput_samples_per_second,
                sep="\t",
            )


if __name__ == "__main__":
    main()
