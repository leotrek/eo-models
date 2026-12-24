# Independent contribution roadmap

The foundation, synthetic reference and thermal detection research baseline (#5) are implemented.
The remaining contributions are planned. Every issue can proceed independently and owns
its own implementation, adapters, dependencies, config, tests, docs and examples.
No issue depends on another unfinished issue or another LeoTrek repository.

| Contribution | Directory | GitHub issue | Milestone |
| --- | --- | --- | --- |
| end-to-end U-Net wildfire segmentation | `models/wildfire/unet-segmentation/` | [#1](https://github.com/leotrek/eo-models/issues/1) | Wildfire AI Models |
| end-to-end MobileNetV3 wildfire classification | `models/wildfire/mobilenet-classification/` | [#2](https://github.com/leotrek/eo-models/issues/2) | Wildfire AI Models |
| end-to-end MobileNetV3 wildfire segmentation | `models/wildfire/mobilenet-segmentation/` | [#3](https://github.com/leotrek/eo-models/issues/3) | Wildfire AI Models |
| end-to-end SegFormer wildfire segmentation | `models/wildfire/segformer-segmentation/` | [#4](https://github.com/leotrek/eo-models/issues/4) | Wildfire AI Models |
| thermal wildfire detection | `models/wildfire/thermal-detection/` | [#5](https://github.com/leotrek/eo-models/issues/5) | Wildfire AI Models |
| optical and thermal wildfire detection through multisensor fusion | `models/wildfire/optical-thermal-fusion/` | [#6](https://github.com/leotrek/eo-models/issues/6) | Wildfire AI Models |
| burned-area segmentation | `models/wildfire/burned-area-segmentation/` | [#7](https://github.com/leotrek/eo-models/issues/7) | Wildfire AI Models |
| wildfire spread forecasting | `models/wildfire/spread-forecasting/` | [#8](https://github.com/leotrek/eo-models/issues/8) | Wildfire AI Models |
| wildfire dataset generation using VIIRS observations | `datasets/wildfire/viirs-weak-labeling/` | [#9](https://github.com/leotrek/eo-models/issues/9) | Wildfire Datasets |
| a model quantization toolkit | `optimization/quantization/` | [#10](https://github.com/leotrek/eo-models/issues/10) | Model Optimization |
| a model pruning toolkit | `optimization/pruning/` | [#11](https://github.com/leotrek/eo-models/issues/11) | Model Optimization |
| a knowledge distillation toolkit | `optimization/knowledge-distillation/` | [#12](https://github.com/leotrek/eo-models/issues/12) | Model Optimization |
| memory-efficient EO inference | `inference/memory-efficient-inference/` | [#13](https://github.com/leotrek/eo-models/issues/13) | Edge Inference |
| NVIDIA Jetson inference optimization | `inference/jetson-optimization/` | [#14](https://github.com/leotrek/eo-models/issues/14) | Edge Inference |
| cross-platform AI inference benchmarking | `benchmarks/cross-platform-inference/` | [#15](https://github.com/leotrek/eo-models/issues/15) | Hardware Benchmarking |

All five thematic milestones may progress simultaneously. No contributors are assigned
by initialization. Optimization/inference/benchmark work uses existing public or locally
generated models; model work includes its own complete data-to-prediction pipeline.

Implemented: lightweight core contracts, validation, artifact integrity, CLI, templates,
isolated contribution CI and examples/reference-model. Production models, optimization
techniques and hardware benchmark runners remain unimplemented. No scheduling,
orchestration, split/distributed computing or proprietary platform behavior is included.

See [verified references](references.md) and [publication records](contribution-issues/published.json).
