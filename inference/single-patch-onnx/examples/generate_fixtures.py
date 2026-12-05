"""Deterministically build and verify the example ONNX model and CHW .npy patch."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

EXAMPLE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXAMPLE_DIR.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.example.json"
EXPECTED_OUTPUT = EXAMPLE_DIR / "expected_output.json"


def build_tiny_onnx_model() -> onnx.ModelProto:
    """Create an original deterministic fixed-shape [1, 3, 4, 4] -> [1, 2] ONNX model."""
    weights = np.array(
        [
            [1.0, -0.5, 0.25],
            [-0.5, 1.0, 0.5],
        ],
        dtype=np.float32,
    )
    bias = np.array([-0.5, 0.25], dtype=np.float32)

    weight_init = numpy_helper.from_array(weights, name="fc_weight")
    bias_init = numpy_helper.from_array(bias, name="fc_bias")

    patch_input = helper.make_tensor_value_info("patch", TensorProto.FLOAT, [1, 3, 4, 4])
    logits_output = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])

    gap_node = helper.make_node(
        "GlobalAveragePool",
        inputs=["patch"],
        outputs=["pooled"],
        name="global_avg_pool",
    )
    flatten_node = helper.make_node(
        "Flatten",
        inputs=["pooled"],
        outputs=["flat"],
        axis=1,
        name="flatten_channels",
    )
    gemm_node = helper.make_node(
        "Gemm",
        inputs=["flat", "fc_weight", "fc_bias"],
        outputs=["logits"],
        transB=1,
        name="linear_head",
    )

    graph = helper.make_graph(
        nodes=[gap_node, flatten_node, gemm_node],
        name="tiny_single_patch_eo_linear",
        inputs=[patch_input],
        outputs=[logits_output],
        initializer=[weight_init, bias_init],
    )

    model = helper.make_model(
        graph,
        producer_name="eo-models-single-patch-onnx",
        producer_version="0.1.0",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def build_synthetic_chw_patch() -> np.ndarray:
    """Create a deterministic (3, 4, 4) float32 CHW patch with exact dyadic band means."""
    band0 = np.tile(np.array([0.25, 0.75], dtype=np.float32), 8).reshape(4, 4)
    band1 = np.tile(np.array([0.5, 1.5], dtype=np.float32), 8).reshape(4, 4)
    band2 = np.tile(np.array([0.0, 0.25, 0.25, 0.5], dtype=np.float32), 4).reshape(4, 4)
    return np.stack([band0, band1, band2], axis=0).astype(np.float32)


def generate_fixtures(output_dir: Path) -> tuple[Path, Path, str]:
    """Write deterministic model.onnx, patch.npy, and model.sha256 into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.onnx"
    patch_path = output_dir / "patch.npy"
    digest_path = output_dir / "model.sha256"

    model = build_tiny_onnx_model()
    model_bytes = model.SerializeToString(deterministic=True)
    model_path.write_bytes(model_bytes)
    sha256_hex = hashlib.sha256(model_bytes).hexdigest().lower()
    digest_path.write_text(f"{sha256_hex}\n", encoding="utf-8")

    patch = build_synthetic_chw_patch()
    np.save(patch_path, patch, allow_pickle=False)
    return model_path, patch_path, sha256_hex


def verify_example(output_dir: Path | None = None) -> None:
    """Build fixtures, run CLI CPU inference, and verify against expected_output.json."""
    first_bytes = build_tiny_onnx_model().SerializeToString(deterministic=True)
    second_bytes = build_tiny_onnx_model().SerializeToString(deterministic=True)
    if first_bytes != second_bytes:
        raise RuntimeError("ONNX fixture serialization is non-deterministic")

    def _run_in_dir(target_dir: Path) -> None:
        model_path, patch_path, sha256_hex = generate_fixtures(target_dir)
        actual_output_path = target_dir / "actual_output.json"
        cmd = [
            sys.executable,
            "-m",
            "single_patch_onnx",
            "--model",
            str(model_path),
            "--sha256",
            sha256_hex,
            "--config",
            str(DEFAULT_CONFIG),
            "--input",
            str(patch_path),
            "--output",
            str(actual_output_path),
        ]
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)

        actual_text = actual_output_path.read_text(encoding="utf-8")
        actual_data = json.loads(actual_text)
        expected_text = EXPECTED_OUTPUT.read_text(encoding="utf-8")
        expected_data = json.loads(expected_text)
        if actual_data.get("model_sha256") != sha256_hex:
            raise AssertionError(
                f"Verified digest mismatch: {actual_data.get('model_sha256')} != {sha256_hex}"
            )
        for key in ("schema_version", "provider", "effective_input_config", "output"):
            if actual_data.get(key) != expected_data.get(key):
                raise AssertionError(
                    f"Output mismatch for {key!r} against {EXPECTED_OUTPUT}:\n"
                    f"actual={actual_data.get(key)}\nexpected={expected_data.get(key)}"
                )
        print(
            f"Verified single-patch ONNX inference: sha256={sha256_hex} "
            f"output={actual_data['output']['values']}"
        )

    if output_dir is None:
        with tempfile.TemporaryDirectory(prefix="single-patch-verify-") as tmp:
            _run_in_dir(Path(tmp))
    else:
        _run_in_dir(output_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write generated model.onnx, patch.npy, and model.sha256.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run end-to-end verification against examples/expected_output.json.",
    )
    args = parser.parse_args()

    if args.verify:
        verify_example(args.output_dir)
        return 0

    target = args.output_dir if args.output_dir is not None else EXAMPLE_DIR / "artifacts"
    model_path, patch_path, sha256_hex = generate_fixtures(target)
    print(f"Generated model: {model_path}")
    print(f"Generated patch: {patch_path}")
    print(f"Model SHA-256:   {sha256_hex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
