# Bounded CPU inference for patch collections

Run a frozen ONNX classifier over pre-extracted NumPy patches, one batch at a
time. The output contains one prediction per manifest row in original order.
This runner has no training, raster extraction, tiling, spatial reconstruction,
accelerator or benchmark stage.

## Clean installation and offline example

Start at the repository root with Python 3.13 (Python 3.11+ with compatible
wheels). Install the foundation and local runtime dependencies first.
The example and test manifests are optional for inference with your own model.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install .
cd inference/batched-patches
python -m pip install -r requirements.txt
python -m pip install -r requirements-example.txt -r requirements-test.txt

# All following steps run offline
python -m pytest tests
work=$(mktemp -d)
digest=$(python examples/generate.py "$work/patches")
eo-models artifact verify "$work/patches/classifier.onnx" --sha256 "$digest"
python runner.py --manifest "$work/patches/manifest.jsonl" \
  --model "$work/patches/classifier.onnx" --sha256 "$digest" \
  --config config.json --output "$work/results.jsonl"
cat "$work/results.jsonl"
```

The example generator requires a new directory and prints the model SHA-256.
It creates five 3×4×4 patches filled with −2, 1, −1, 2 and 3. The opset 12
classifier returns logits [−mean, mean] over each patch. Expect IDs patch-0
through patch-4 and labels low, high, low, high, high. The first probability
vector is approximately [0.982014, 0.017986]. Default batches contain 2, 2
and 1 patches. Tests compare against individual calls on the same model with
relative tolerance 1e-6 and observe the order of loads and runtime calls.

## Input contracts

Each UTF-8 JSON Lines manifest contains at least one row. For example,

```json
{"version":1,"id":"scene-1/patch-7","path":"scene-1/7.npy"}
```

Each row requires exactly these fields. IDs are unique, case-sensitive,
nonblank strings preserved verbatim. Paths must be relative to the manifest
directory and end in .npy. Absolute paths, parent traversal and symlinks
resolving outside that directory fail. Use stable local files throughout a run.
Retain acquisition times, coordinates and other upstream metadata keyed by ID.
The runner has no geospatial or ground-truth fields and infers no unknown labels.

[config.json](config.json) is a complete example. All fields are required.
Unknown keys are errors. Copy the file to change the batch size or model contract.

| Field | Meaning |
| --- | --- |
| version | Integer 1 |
| bands | Unique, nonblank channel names in storage order, default red, green, blue |
| shape | Three positive integers C, H, W. C must equal the band count |
| classes | At least two unique, nonblank names in model column order |
| output | logits for stable row-wise softmax or probabilities for validated passthrough |
| scale, offset | Finite scalars applied to every channel as raw × scale + offset |
| nodata | Numeric sentinel checked before scaling, or null to disable sentinel checks |
| batch_size | Positive integer limiting patches per CPU call |

Patches must be native float32 CHW arrays. No pickle loading, implicit casting,
transposition or fitted normalization is performed. Any nonfinite pixel,
sentinel match or nonfinite processed value fails the run. Band and class
meaning must come from the producer. Array shape alone cannot verify them.

Supply a trusted, self-contained ONNX file and an independently known SHA-256
of its bytes. External tensor files are outside the checksum contract. The
session requires one float32 input [N,C,H,W] and one float32 output [N,K],
with dynamic leading dimensions and fixed feature dimensions matching the
configuration. Use models with independent samples and support for every
batch size from 1 to the configured maximum. Fixed batches are rejected.
The final call uses the actual remaining count without padding or dropping rows.
Probability values must be finite in [0,1] with row sums within 1e-5 of one.

## Outputs and limits

Each JSON Lines prediction contains version 1, id, ordered classes, probabilities,
label (first maximum), model_sha256, config_sha256 over the original configuration
bytes and runtime_version for ONNX Runtime. Keep the config with the results.
The Python entry point is runner.run(manifest, model, sha256, config, output).
Pass pathlib.Path objects and a hexadecimal digest string. It returns Stats
on success and raises on failure.

The runner writes to a private temporary directory beside the requested output.
An atomic hard link publishes the closed file after all rows succeed. Use an
existing writable parent on a filesystem supporting hard links. Existing paths
including source files and dangling links are refused. Normal exceptions clean
up staging files. Abrupt termination may leave a temporary directory.
Exit codes are 0 for success, 1 for runtime failure and 2 for CLI usage errors.

The JSON summary on stderr reports processed rows in completed batches,
failures (0 or 1, fail-fast), batches completed, peak_buffered_patches and
elapsed_seconds including setup and publication. On failure, processed rows
refer to staged work only. One reusable batch holds 4 × batch_size × C × H × W
bytes plus a read-only patch mapping, validation temporaries, predictions and
runtime allocations. Duplicate detection retains all IDs in memory. Tensor
buffering is bounded independently of collection length. Budget for the full
configured batch even on short manifests.

## Provenance and optional evaluation

The original code, synthetic patch generator and weight-free fixture are
provided under the repository Apache-2.0 license. No third-party data or
pretrained weights are bundled. NumPy uses BSD-3-Clause, ONNX Runtime and
Pydantic use MIT, ONNX uses Apache-2.0 and pytest uses MIT.
For optional local evaluation, repeat the runner command with your own
authorized manifest, model, verified digest and matching config. Check dataset
and weight permissions independently. Only synthetic CPU correctness was
tested. No real-world classification accuracy is claimed.
