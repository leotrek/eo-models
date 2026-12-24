"""Offline ONNX precision comparison for a synthetic two-band patch classifier."""

import argparse
import json
import platform
import resource
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
from numpy.typing import NDArray
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static  # type: ignore[import-untyped]

from eo_models.core import BenchmarkMetadata
from eo_models.core.artifacts import sha256_file, verify_artifact
from eo_models.core.metadata import Precision, Threads

Array = NDArray[np.float32]
SHAPE = [1, 2, 16, 16]
TOL = {"float32": 1e-5, "float16": 0.002, "int8": 0.04}
CPU = "CPUExecutionProvider"
WARMUP, RUNS = 10, 100


def samples(seed: int, count: int) -> Array:
    return np.random.default_rng(seed).random((count, *SHAPE), dtype=np.float32)


def weights(seed: int) -> Array:
    w = np.random.default_rng(seed).uniform(0.08, 0.12, 256).astype(np.float32)
    contrast = np.concatenate((-w, w))
    return np.stack((-contrast, contrast), axis=1)


def model(w: Array, half: bool) -> onnx.ModelProto:
    # Explicit FP16 MatMul with FP32 public I/O and softmax.
    nodes = [h.make_node("Flatten", ["x"], ["flat"])]
    if half:
        nodes.append(h.make_node("Cast", ["flat"], ["half"], to=T.FLOAT16))
    nodes.append(
        h.make_node(
            "MatMul",
            ["half" if half else "flat", "w"],
            ["scores" if half else "logits"],
            name="contrast",
        )
    )
    if half:
        nodes.append(h.make_node("Cast", ["scores"], ["logits"], to=T.FLOAT))
    nodes.append(h.make_node("Softmax", ["logits"], ["p"]))
    graph = h.make_graph(
        nodes,
        "contrast",
        [h.make_tensor_value_info("x", T.FLOAT, SHAPE)],
        [h.make_tensor_value_info("p", T.FLOAT, [1, 2])],
        [numpy_helper.from_array(w.astype(np.float16) if half else w, "w")],
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)


class Calibration:
    def __init__(self, data: Array) -> None:
        self.rows = iter(data)

    def get_next(self) -> dict[str, Array] | None:
        x = next(self.rows, None)
        return None if x is None else {"x": x}


def optimize(out: Path, seed: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    w = weights(seed)
    for name in ("float32", "float16"):
        onnx.save(model(w, name == "float16"), out / f"{name}.onnx")
    quantize_static(
        str(out / "float32.onnx"),
        str(out / "int8.onnx"),
        Calibration(samples(seed + 1, 64)),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul"],
    )
    for name in TOL:
        onnx.checker.check_model(str(out / f"{name}.onnx"))
    config = dict(
        seed=seed,
        calibration_seed=seed + 1,
        evaluation_seed=seed + 2,
        calibration_count=64,
        evaluation_count=256,
        shape=SHAPE,
        bands=["red", "nir"],
        strategy="static MinMax QDQ S8S8 MatMul",
        atol=TOL,
        numpy=np.__version__,
        onnx=onnx.__version__,
        runtime=ort.__version__,
        sha256={k: sha256_file(out / f"{k}.onnx") for k in TOL},
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))


def session(path: Path) -> ort.InferenceSession:
    if CPU not in ort.get_available_providers():
        raise RuntimeError(f"{path.stem}: CPU provider unavailable")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    runtime = ort.InferenceSession(str(path), options, providers=[CPU])
    runtime.disable_fallback()
    if runtime.get_providers() != [CPU]:
        raise RuntimeError(f"{path.stem}: unexpected provider")
    return runtime


def validate(p: Array, reference: Array, tol: float) -> None:
    if p.shape != reference.shape or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid probabilities")
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(p, reference, atol=tol, rtol=0)


def compare(out: Path, precision: Precision, benchmark: bool) -> None:
    config = json.loads((out / "config.json").read_text())
    path = out / f"{precision}.onnx"
    digest = verify_artifact(path, config["sha256"][precision])
    if config["evaluation_seed"] == config["calibration_seed"]:
        raise ValueError("Overlapping calibration and evaluation")
    if config["shape"] != SHAPE or config["bands"] != ["red", "nir"]:
        raise ValueError("Expected NCHW red, nir patches")
    data = samples(config["evaluation_seed"], config["evaluation_count"])
    runtime = session(path)
    p = np.concatenate([runtime.run(None, {"x": x})[0] for x in data])
    scores = np.exp(data.reshape(len(data), -1) @ weights(config["seed"]))
    native = (scores / scores.sum(axis=1, keepdims=True)).astype(np.float32)
    validate(p, native, TOL[precision])
    labels = data[:, 0, 1].mean((1, 2)) > data[:, 0, 0].mean((1, 2))
    baseline = native.argmax(1)
    accuracy = float((p.argmax(1) == labels).mean())
    report = dict(
        precision=precision,
        sha256=digest,
        bytes=path.stat().st_size,
        synthetic_accuracy=accuracy,
        accuracy_drop=float((baseline == labels).mean()) - accuracy,
        agreement=float((p.argmax(1) == baseline).mean()),
        max_error=float(abs(p - native).max()),
        real_eo_accuracy=None,
    )
    if benchmark:
        feed = {"x": data[0]}
        times = []
        for _ in range(WARMUP + RUNS):
            start = perf_counter_ns()
            runtime.run(None, feed)
            times.append((perf_counter_ns() - start) / 1e6)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        record = BenchmarkMetadata(
            schema_version="1.0",
            model_identifier="synthetic-contrast",
            model_version="1",
            artifact_sha256=digest,
            hardware_identifier=platform.platform(),
            cpu_architecture=platform.machine(),
            cpu_model=platform.processor() or "unknown",
            gpu=None,
            available_memory_bytes=None,
            operating_system=platform.system(),
            backend=CPU,
            backend_version=ort.__version__,
            precision=precision,
            input_shape=SHAPE,
            batch_size=1,
            threads=Threads(intra_op=1, inter_op=1),
            warmup_iterations=WARMUP,
            measured_iterations=RUNS,
            mean_latency_ms=float(np.mean(times[WARMUP:])),
            peak_process_memory_bytes=rss * (1 if sys.platform == "darwin" else 1024),
            methodology="Synthetic first held-out patch, perf_counter_ns around session.run; "
            "fresh process peak RSS including imports and evaluation. Graph precision only.",
            timestamp=datetime.now(UTC),
        )
        (out / f"{precision}.json").write_text(record.model_dump_json(indent=2))
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["optimize", "evaluate", "benchmark"])
    parser.add_argument("--out", type=Path, default=Path("build"))
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--precision", choices=TOL)
    args = parser.parse_args()
    if args.command == "optimize":
        optimize(args.out, args.seed)
    elif args.precision:
        compare(args.out, args.precision, args.command == "benchmark")
    else:
        for key in TOL:
            subprocess.run(
                [sys.executable, __file__, *sys.argv[1:], "--precision", key], check=True
            )
