# Cross-platform CPU inference benchmark

Measure synchronous ONNX Runtime calls on materialized synthetic RGB batches.
The only provider is CPUExecutionProvider, including on machines with a GPU.
No raster processing, export pipeline, containers, training, runtime conversion,
other contributions or network access during execution are involved.

## Clean installation

From the checkout root, choose one fresh environment on the target machine.
Use 64-bit Python 3.13 as in CI, or Python 3.11–3.13 with compatible wheels.
On Jetson use a separate interpreter if the system Python is older. Check that
the platform and libc have wheels for the declared ONNX and runtime versions.
A missing wheel stops installation. This procedure installs no drivers or CUDA.

```sh
# Choose ONE on the corresponding host
python3.13 -m venv .venv-pi       # Raspberry Pi, 64-bit Linux ARM64
python3.13 -m venv .venv-jetson   # Jetson, Linux ARM64
python3.13 -m venv .venv-amd64    # AMD64 Linux
python3.13 -m venv .venv-gpuhost  # Linux GPU workstation, CPU baseline
python3.13 -m venv .venv-mac      # Apple Silicon

# Set target to pi, jetson, amd64, gpuhost or mac
target=amd64
. ".venv-$target/bin/activate"
python -m pip install .
cd benchmarks/cross-platform-inference
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip install -r requirements-test.txt
python -m pytest tests -m 'not hardware'
sh examples/run.sh /tmp/rgb-example
```

The example requires a new output directory. It validates metadata, verifies
the artifact and prints a descriptive table alongside the recorded Mac run.

## Run on each target

```sh
python benchmark.py run /tmp/rgb-1 --config config.yaml --hardware "$target" \
  --provider CPUExecutionProvider --batch 1 --layout NCHW --height 256 --width 256 \
  --warmups 10 --iterations 500 --threads 1 --seed 15
python benchmark.py run /tmp/rgb-4 --hardware "$target" --batch 4 --layout NHWC
python benchmark.py compare /tmp/rgb-1/benchmark.json /tmp/rgb-4/benchmark.json
eo-models benchmark validate /tmp/rgb-1/benchmark.json
```

Each CLI option overrides its YAML field. Default settings in config.yaml
use one 64×64 patch, one intra-op thread, sequential execution, one inter-op
thread, 10 warmups and 100 repetitions. Use a distinct hardware ID per machine.
Use --cpu-override when the OS returns a generic name. Supply --gpu,
--power-mode and --thermal-state only from actual inventory or observation.
These annotations default to null. The host snapshot includes available RAM
and reported clock in MHz when accessible. Neither measures sustained clocks
or throttling. Small boards should start with defaults. Each input and output
requires 12 × batch × height × width bytes plus runtime and verification buffers.

For Python use from this directory, call benchmark.run(config, new_directory)
with a benchmark.Config validated from YAML via Config.model_validate.
It returns a core BenchmarkMetadata. Each run produces three files together.
Existing directories are refused and failed staging directories are cleaned up.

* sigmoid.onnx is a locally generated, checked opset 17 graph with fixed dimensions.
* benchmark.json contains the validated record, UTC start and SHA-256 of those bytes.
* raw.json contains effective settings, host and package versions, session load,
  transfer fields and every timed duration in milliseconds.

## Model card and rights

The original synthetic fixture uses NumPy default_rng with seed 15 by default.
Input rgb is uniform float32 in [0,1), red, green, blue in NCHW or NHWC order,
without further normalization. All pixels are valid. There are no labels,
nodata, acquisition times, coordinates or georeferencing. Output scores is
the elementwise sigmoid on the same grid and channels. The final result is
checked against NumPy. Scores have no class or calibrated probability meaning.
This measures runtime overhead and a simple activation, with no wildfire
accuracy or representative production workload claim.

Code and the locally generated fixture follow the repository Apache-2.0
license. No external dataset, pretrained weights or third-party model is used
or redistributed. There is no real-data evaluation. See the
[ONNX operator definition](https://onnx.ai/onnx/operators/onnx__Sigmoid.html)
and [runtime API](https://onnxruntime.ai/docs/api/python/api_summary.html).

## Reading measurements

Session construction from disk is timed separately after hashing, so file
caches may be warm. Each perf_counter_ns interval surrounds one blocking
session.run call including Python binding and output creation. Input generation,
warmups, resource sampling and output checks are outside latency. Zero warmups
includes first-call effects. CPU tensors need no device synchronization or
host/device copy. Both transfer times and accelerator metrics are null.
There is no calibrated power meter or energy counter in this adapter. Power,
energy, source, measurement boundary and estimation kind are unavailable.
No wattage or joules are inferred.

Mean and median describe batch latency. P95 is sorted rank ceil(0.95 × calls)
starting at one. Throughput divides total samples by summed call seconds.
Peak RSS is the largest process observation before the loop and after each
call with output live. It includes runtime and interpreter and can miss transient
allocations. CPU percentage uses process user plus system seconds over elapsed
loop seconds including sampling, divided by host logical CPU count, capped at
100%. Counter resolution can produce zero for short runs. Increase iterations
and repeat in fresh processes under controlled load and thermal conditions.

The table preserves separate rows. Match hash, input settings, software,
threads, warmups and measurement conditions before drawing comparisons.
The two example shapes intentionally differ. Hardware tests on Pi, Jetson,
AMD64 and GPU workstations have not been performed. The ARM64 and x86_64
inventory tests use mocks. Run the first command above on each physical host
and retain both JSON files for independent evaluation.

## Recorded example

[Apple M3 record](results/m3/benchmark.json) and [raw observations](results/m3/raw.json)
come from one synthetic run on macOS with Python 3.13.5. The OS reported
a generic ARM processor through Python, so the model was read from sysctl.
Median batch latency was 0.066791 ms and P95 was 0.071166 ms. Regenerate
the ignored model locally using the recorded configuration and ONNX version
(1.24.0) to check its digest. Timing and resource readings will vary.

```sh
python benchmark.py run /tmp/m3-repeat --hardware apple-m3 --cpu-override 'Apple M3' \
  --width 256 --height 256 --iterations 500
eo-models artifact verify /tmp/m3-repeat/sigmoid.onnx \
  --sha256 ed27256a10a1abbc26fdd0e8cb1e5cd0bbeb61239338510e1ebcc0763a890f12
```
