# ONNX precision comparison

[Issue #10](https://github.com/leotrek/eo-models/issues/10) compares a local synthetic
classifier at three precisions. One CLI owns generation, evaluation and CPU measurement.
TensorRT engines, training, real wildfire detection and cross-device profiling are outside scope.

## Run the offline example

From this directory on Linux or macOS with Python 3.13 (3.11+ syntax, CPU wheels required):

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install ../.. -r requirements.txt
python quantize.py optimize --seed 10
python quantize.py evaluate
python quantize.py benchmark > build/comparison.jsonl
eo-models benchmark validate build/int8.json
eo-models artifact verify build/int8.onnx --sha256 "$(python -c 'import json; print(json.load(open("build/config.json"))["sha256"]["int8"])')"
python -m pip install -r requirements-test.txt
python -m pytest tests
```

All commands take `--out DIR` (default `build`). Use a fresh directory per experiment.
Optimize writes three standalone ONNX files and config.json with versions, seeds,
tolerances and SHA-256 digests. Only optimize uses `--seed` (default 10).
Evaluate and benchmark reload and verify the exports. Each prints one JSON line per
precision. Add `--precision float32`, `float16` or `int8` to select one.
Benchmark also writes one BenchmarkMetadata JSON file per precision. To repeat on a
second CPU, copy the exports with config.json and run the same benchmark there.

## Reference model card and protocol

* Input x is float32 NCHW [1,2,16,16], red then near-infrared, uniform [0,1)
  with identity normalization. All synthetic pixels and labels are valid. There are
  no acquisition times or geospatial coordinates. Real imagery, nodata and unknown
  labels are unsupported.
* The seeded linear classifier weights each pixel's NIR minus red contrast.
  Output p is float32 [1,2] softmax in class order nonpositive, positive.
  Ground truth uses unweighted mean contrast > 0. No training is needed.
* FP32 uses Flatten, MatMul and Softmax (opset 17). FP16 casts the flattened
  input and weights for MatMul and restores FP32 logits. Static INT8 uses
  [ONNX Runtime QDQ](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
  with signed activations and weights on MatMul only. MinMax calibration uses
  64 patches from the same distribution (seed + 1). Evaluation uses 256 fresh
  patches (seed + 2). Other seeds can expose clipping beyond calibration extrema.
* Accuracy drop is native NumPy FP32 accuracy minus export accuracy. Agreement
  compares argmax classes with NumPy. Finite, normalized probabilities must
  match within absolute errors of 1e-5, 0.002 and 0.04 respectively.
  Failures stop the command. These thresholds apply only to this fixture.
* CPUExecutionProvider is required. Missing providers and unsupported operations
  raise errors. FP16 can be promoted internally to FP32 and INT8 kernel fusion
  depends on the CPU and runtime build. Precision describes the graph.
* Code, generated data and generated weights each use the repository's
  [Apache-2.0 license](../../LICENSE). No external datasets or pretrained weights.
  There is no real-data or accelerator evaluation in this example.

## Local synthetic results

[Recorded run](results/comparison.jsonl) on macOS arm64, Python 3.13.5,
ONNX Runtime 1.32.0, seed 10. See [configuration](results/config.json).

| Graph | Bytes | Accuracy | Mean µs | Peak RSS bytes |
|---|---:|---:|---:|---:|
| FP32 | 4262 | 94.53% | 3.28 | 101548032 |
| FP16 | 2280 | 94.53% | 3.16 | 101761024 |
| INT8 | 2112 | 94.92% | 3.58 | 101826560 |

Each graph ran in a fresh process with one intra-op and one inter-op thread.
Timing covers session.run on the first held-out patch, 10 warmups then 100 calls.
Peak RSS includes imports, session creation and evaluation. Runtime overhead dominates
this tiny example. INT8 roughly halved file size and took longer here. Energy,
accelerator memory and real EO quality are unmeasured. These results cannot establish
onboard performance or wildfire accuracy.
