# eo-models

Standalone Earth Observation AI contributions, maintained by **LeoTrek AI GmbH**.
Reproducible models and transparent resource measurements help EO applications move
between conventional cloud, edge and space computing environments. Wildfire intelligence
motivates the initial catalog; the interfaces also accommodate flood detection, maritime
monitoring and vegetation monitoring.

The repository does not depend on another LeoTrek repository, proprietary components,
submodules or infrastructure. Standard data formats and documented interfaces provide
interoperability. Every roadmap contribution is a complete independently installable,
executable and testable project; contributors can work simultaneously in separate directories.

## Implemented foundation

- Versioned model, dataset and benchmark metadata; JSON/YAML serialization and JSON Schemas.
- Streaming SHA-256 artifact calculation/verification and clear validation errors.
- Framework-free metadata/artifact CLI, tensor validation and optional structural interfaces.
- Independently packaged synthetic reference: train, evaluate, infer, export and local timing.
- Five contribution templates, offline tests, isolated changed-contribution CI and build workflows.

The catalog includes a [thermal detection research baseline](models/wildfire/thermal-detection/).
The remaining 14 contributions are reserved. No production wildfire models are included.

## Installation and CLI

Python 3.11–3.14. The base needs only NumPy, Pydantic, PyYAML and Typer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
eo-models --help
eo-models --version
eo-models model validate tests/fixtures/model.yaml
eo-models model inspect tests/fixtures/model.yaml
eo-models dataset validate tests/fixtures/dataset.yaml
eo-models benchmark validate tests/fixtures/benchmark.json
eo-models artifact verify /path/to/model.onnx --sha256 YOUR_64_HEX_DIGEST
```

PyTorch, TensorFlow, ONNX, ONNX Runtime, CUDA and TensorRT are not base dependencies.
Each contribution declares its own dependencies, with training separated from CPU inference.
GPU drivers and CUDA are never installed automatically. See [getting started](docs/getting-started.md).

## Architecture

```text
src/eo_models/core/        metadata, interfaces, validation, artifacts, exceptions
src/eo_models/cli.py       lightweight CLI
models/wildfire/           thermal baseline and seven model reservations
datasets/wildfire/         VIIRS weak-label generation reservation
optimization/             three independent optimization reservations
inference/                two standalone inference reservations
benchmarks/               cross-platform benchmark reservation
schemas/                  model, dataset and benchmark JSON Schemas
templates/                model, dataset, optimization, inference and benchmark guides
examples/reference-model/ implemented independent synthetic contribution
tests/                    offline unit/integration tests and fixtures
docs/                     developer guides, verified references and issue roadmap
.github/                  isolated CI, build and contribution templates
```

Individual images default to CHW and batches to NCHW; alternative layouts are declared in
metadata. Band order, dtype, normalization, output semantics, geospatial metadata and nodata
are explicit. No contribution must use the same internal implementation as another.
See [architecture](docs/architecture.md) and [metadata contracts](docs/model-metadata.md).

## Contribution catalog

| Contribution | Assigned directory |
| --- | --- |
| U-Net active-fire segmentation | [unet-segmentation](models/wildfire/unet-segmentation/) |
| MobileNetV3 image classification | [mobilenet-classification](models/wildfire/mobilenet-classification/) |
| MobileNetV3 segmentation | [mobilenet-segmentation](models/wildfire/mobilenet-segmentation/) |
| SegFormer segmentation | [segformer-segmentation](models/wildfire/segformer-segmentation/) |
| Thermal detection | [thermal-detection](models/wildfire/thermal-detection/) |
| Optical/thermal fusion | [optical-thermal-fusion](models/wildfire/optical-thermal-fusion/) |
| Burned-area segmentation | [burned-area-segmentation](models/wildfire/burned-area-segmentation/) |
| Spread forecasting research | [spread-forecasting](models/wildfire/spread-forecasting/) |
| VIIRS weak labels | [viirs-weak-labeling](datasets/wildfire/viirs-weak-labeling/) |
| Quantization | [quantization](optimization/quantization/) |
| Structured pruning | [pruning](optimization/pruning/) |
| Knowledge distillation | [knowledge-distillation](optimization/knowledge-distillation/) |
| Bounded raster inference | [memory-efficient-inference](inference/memory-efficient-inference/) |
| NVIDIA Jetson optimization | [jetson-optimization](inference/jetson-optimization/) |
| Cross-platform benchmarking | [cross-platform-inference](benchmarks/cross-platform-inference/) |

The [roadmap](docs/roadmap.md) links the individually published issues and five parallel thematic
milestones. Models include their own adapters, preprocessing, training, evaluation and inference.
Optimization/inference/benchmark contributions use existing public or locally generated models.
None waits for another unfinished contribution. See [verified references](docs/references.md).

## Working reference example

Use a new environment for this implemented NumPy-only toy classifier:

```bash
python -m venv /tmp/eo-reference-env
/tmp/eo-reference-env/bin/python -m pip install . ./examples/reference-model
/tmp/eo-reference-env/bin/eo-reference --output-dir /tmp/eo-reference-results
```

It generates original synthetic imagery, trains a three-feature logistic model, evaluates on
independent generated samples, exports portable JSON weights, runs inference, validates metadata
and measures illustrative local latency. Optional ONNX export/runtime is installed only through
the example's own extras. Synthetic scores are not evidence of real-world wildfire accuracy.
See the [reference README](examples/reference-model/README.md) for tests and inference-only setup.

## Contributing and compatibility

Choose a scoped issue, discuss the approach and work primarily in its assigned directory.
Copy a [template](templates/), provide your own dependency manifests and `ci.json`, and run
independent synthetic tests. CI discovers affected directories and uses one virtual environment
per contribution; no central registration is needed and incompatible ML stacks stay isolated.
Read [CONTRIBUTING.md](CONTRIBUTING.md), the [contribution guide](docs/contribution-guide.md),
[model guide](docs/model-contributions.md) and [benchmark guide](docs/benchmarking.md).

ARM64 and AMD64 are portability targets. Wheel availability varies by OS/library/Python;
CI covers Linux AMD64 and ARM64 foundation execution. Jetson/Raspberry Pi/GPU compatibility
must be demonstrated by each contribution, not inferred from synthetic CPU tests. No flight
qualification or operational emergency-response validation is claimed.

## License and artifacts

Prepared under Apache License 2.0 ([LICENSE](LICENSE)), consistent with the inspected LeoTrek
open-source licensing policy. Maintainer approval is required before package/model artifact
release; no automatic publication workflow exists. Dataset, source-code and model-weight rights
are tracked independently. Large datasets/weights belong in versioned releases or external
artifact storage with SHA-256 verification; third-party weights require redistribution permission.
