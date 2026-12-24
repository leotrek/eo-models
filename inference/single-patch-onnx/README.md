# Single-Patch CPU ONNX Inference (`single-patch-onnx`)

Status: Implemented for Issue #20 ("Run validated single-patch ONNX inference on CPU").

Self-contained, CPU-only ONNX Runtime inference runner for one Earth Observation (EO) patch stored as a numeric `CHW` `.npy` array. Validates the configuration schema, verifies the local ONNX model's SHA-256 checksum **before** creating an `onnxruntime.InferenceSession`, enforces exact `CPUExecutionProvider` usage and tensor signatures, and writes raw model outputs as strict JSON (`allow_nan=False`) using atomic file replacement with overwrite protection.

## Clean-Environment Installation

Use Python 3.11–3.14. Start at the repository root and run the following commands in Bash or Zsh.

```bash
cd inference/single-patch-onnx
```

### Runtime-only (CPU inference)

Complete this step for both inference and development. No training frameworks, `onnx`, or GPU/CUDA packages are installed in the runtime environment.

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps .
```

### Development and test environment (adds `onnx` and `pytest`)

`onnx` is used **only** for synthetic fixture generation and tests (`examples/generate_fixtures.py` and `tests/`).

```bash
python -m pip install -r requirements.txt -r requirements-test.txt
python -m pip install --no-deps .
```

## Offline quickstart

Use the activated development environment above. Package installation may require network access. The example and tests run offline once installed.

Use a dedicated directory for fixtures. Rerunning the generator replaces `model.onnx`, `patch.npy` and `model.sha256` in that directory. The inference command protects an existing `output.json`. To repeat the run, choose a new output path or explicitly pass `--overwrite`.

1. Generate the deterministic synthetic ONNX model (`[1, 3, 4, 4] -> [1, 2]`), `(3, 4, 4)` `CHW` `.npy` patch, and SHA-256 digest (kept out of Git via `.gitignore`):

```bash
python examples/generate_fixtures.py --output-dir examples/artifacts
```

2. Run validated CPU inference using the generated SHA-256 digest:

```bash
single-patch-onnx \
  --model examples/artifacts/model.onnx \
  --sha256 "$(cat examples/artifacts/model.sha256)" \
  --config config.example.json \
  --input examples/artifacts/patch.npy \
  --output examples/artifacts/output.json
```

The raw values in `examples/artifacts/output.json` should be `[[-0.4375, 1.125]]`. You can delete the generated files after checking the result.

3. Alternatively, skip steps 1 and 2 and run the full deterministic self-check against [`examples/expected_output.json`](examples/expected_output.json):

```bash
python examples/generate_fixtures.py --verify
```

4. Run the offline CPU test suite.

```bash
pytest tests -m "not hardware"
```

The isolated CI runner creates a fresh environment and may download packages. Run it from the repository root.

```bash
python scripts/contributions.py --run inference/single-patch-onnx
```

## CLI Contract

```text
single-patch-onnx --model PATH --sha256 HEX64 --config PATH --input PATH --output PATH [--overwrite]
```

Also runnable as `python -m single_patch_onnx ...`.

- `--model`: Local path to the `.onnx` artifact (required; remote URIs are rejected, artifacts are never downloaded).
- `--sha256`: Expected 64-character hexadecimal SHA-256 digest of `--model` (required). The runner reads the model into memory once, verifies its digest and passes those same bytes to ONNX Runtime. Use a self-contained model with embedded weights. External weight files are unsupported.
- `--config`: Local path to the strict JSON configuration file (required).
- `--input`: Local path to a numeric `CHW` `.npy` patch (required).
- `--output`: Destination path for the strict JSON inference result (required).
- `--overwrite`: Allow replacing `--output` if it already exists. Without `--overwrite`, existing outputs are never modified.

## Configuration Schema

See [`config.example.json`](config.example.json). Unknown keys, missing keys, non-standard JSON constants (`NaN`/`Infinity`), and remote URIs are rejected.

```json
{
  "schema_version": "1.0",
  "input": {
    "name": "patch",
    "layout": "NCHW",
    "dtype": "float32",
    "shape": [1, 3, 4, 4],
    "band_order": ["B04", "B08", "B12"]
  },
  "output": {
    "name": "logits",
    "dtype": "float32",
    "shape": [1, 2]
  }
}
```

Contract constraints:
- `schema_version`: Must equal `"1.0"`.
- `input.name` / `output.name`: Non-empty strings without leading/trailing whitespace, and distinct from each other.
- `input.layout`: Must be `"NCHW"`.
- `input.dtype` / `output.dtype`: Must be `"float32"`.
- `input.shape`: Fixed 4-element integer list `[1, C, H, W]` with batch size `1` and positive dimensions `C, H, W > 0` (booleans and dynamic/null dimensions are rejected).
- `input.band_order`: List of `C` unique non-empty band identifiers in exact channel order (`len(band_order) == input.shape[1]`).
- `output.shape`: Non-empty fixed list of positive integers matching the ONNX model's fixed output tensor shape.

## Output JSON Schema

See [`examples/expected_output.json`](examples/expected_output.json). Output is serialized with `json.dumps(..., allow_nan=False)`.

```json
{
  "schema_version": "1.0",
  "provider": "CPUExecutionProvider",
  "model_sha256": "<64-char-lowercase-hex>",
  "effective_input_config": {
    "name": "patch",
    "layout": "NCHW",
    "dtype": "float32",
    "shape": [1, 3, 4, 4],
    "band_order": ["B04", "B08", "B12"]
  },
  "output": {
    "name": "logits",
    "shape": [1, 2],
    "dtype": "float32",
    "values": [[-0.4375, 1.125]]
  }
}
```

- `output.values` contains the **raw** float32 model outputs reshaped as nested JSON lists.
- No `softmax`, `sigmoid`, `argmax`, thresholding, or class probability interpretation is applied.

## Array Layout, Band Order, and Invalid Value Semantics

- **Input layout**: Input `.npy` files must be rank-3 `CHW` arrays matching `(shape[1], shape[2], shape[3])`. Rank-2 `(H, W)` or rank-4 `(1, C, H, W)` inputs are rejected. The runner prepends the singleton batch dimension to form contiguous C-order `NCHW` `float32` (`(1, C, H, W)`).
- **Band order**: Bands are **not** reordered, normalized, or resampled at runtime; the caller must supply channels in the exact `input.band_order` declared in the config, and that effective `band_order` is recorded verbatim in the output JSON.
- **Pickle and dtype safety**: Patches are loaded via `numpy.load(..., allow_pickle=False)`. Pickled `object` arrays, `.npz` archives, booleans (`bool`), complex numbers, strings, and structured/void dtypes are rejected. Integer (`int*`, `uint*`) and floating (`float*`) arrays are accepted and cast to `float32`.
- **Non-finite and overflow rejection**: Any `NaN`, `+Inf`, or `-Inf` in the input patch—or any `float64` value that overflows `float32` finite range on conversion—raises an input validation error. Any non-finite runtime model output raises an output validation error before writing JSON.

## Error and Exit Codes

| Exit code | Exception | Cause |
| --- | --- | --- |
| `0` | — | Inference succeeded and strict JSON output was written. |
| `2` | `ConfigError` / CLI parse error | Invalid CLI flags, missing/unreadable config, schema violation, or remote URI. |
| `3` | `InputValidationError` | Missing/corrupt `.npy`, pickled object array, non-numeric dtype, wrong rank/shape, or `NaN`/`Inf`/overflow values. |
| `4` | `ChecksumMismatchError` | Missing model file, malformed `--sha256` hex string, or SHA-256 mismatch (aborts **before** `InferenceSession`). |
| `5` | `SignatureMismatchError` | `InferenceSession` failure, missing `CPUExecutionProvider`, wrong tensor count/name/dtype, or non-fixed/mismatched tensor shape. |
| `6` | `OutputError` / `OutputExistsError` | Output matching a source even with `--overwrite`, existing output without `--overwrite`, directory at output path, non-finite model output, or atomic write/JSON failure. |

## Output Collision and Cleanup Policy

- **Source protection** — Even with `--overwrite`, an output matching the model, configuration or patch (including symbolic and hard links) fails with exit code 6.
- **Pre-flight and atomic collision check**: If `--output` already exists (or is a symlink) and `--overwrite` is not set, inference aborts with exit code `6` without modifying the existing file.
- **Atomic write**: Serialized JSON is first written to a temporary `.tmp` file in the destination file's parent directory, flushed and `fsync`ed, and then atomically committed (`os.link` + `unlink` when `--overwrite` is false; `os.replace` when `--overwrite` is true). If hard links are unavailable, a no-overwrite write fails safely with exit code 6.
- **Failure cleanup**: Any error during serialization, `fsync`, or commit unlinks the temporary file in a `finally` block so neither partial output files nor stale `.tmp` files remain.

## Provenance and Licensing

- **Code and synthetic fixture license**: Prepared under `Apache-2.0` (subject to the repository [`LICENSE`](../../LICENSE)).
- **Runtime dependencies**: `numpy` and `onnxruntime` (CPU wheel only; no CUDA/TensorRT or training frameworks).
- **Test/example-only dependencies**: `onnx` and `pytest` (`examples/generate_fixtures.py` builds a tiny original `GlobalAveragePool -> Flatten -> Gemm` ONNX model with deterministic weights and synthetic patch data; no third-party weights or real EO datasets are bundled or downloaded).
- **Third-party licenses** — NumPy uses BSD-3-Clause and includes components under additional licenses (0BSD, MIT, Zlib and CC0-1.0 in the inspected installation). ONNX Runtime uses MIT, ONNX uses Apache-2.0 and pytest uses MIT. See the installed distributions for version-specific bundled notices.
- **Verified example digest**: The deterministic synthetic ONNX model built by `examples/generate_fixtures.py` (with `onnx` 1.23.2, `ir_version=9`, opset `17`) produces SHA-256 `4ca2ba8b8b0d0f214be6247694ea5ccfd8c901072b197a4660b62bf6828962d6` and raw logits `[[-0.4375, 1.125]]`.

## Known Limitations

- Supports **single fixed-shape `float32` `NCHW` input** (batch size `1`) and **single fixed-shape `float32` output** only; dynamic axes, multi-input/multi-output graphs, and non-`float32` model signatures are intentionally rejected.
- Executes solely with `providers=["CPUExecutionProvider"]`; GPU/NPU execution providers are out of scope.
- Does not perform raster tiling/windowing, CRS/geotransform propagation, band resampling, nodata masking, or radiance/reflectance normalization.
- The included synthetic fixture verifies deterministic numerical execution and contract enforcement only; it does not represent real-world Earth Observation accuracy or latency benchmarks.
