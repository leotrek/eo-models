"""Shared synthetic ONNX and .npy test fixtures."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG_PATH = PROJECT_ROOT / "config.example.json"
EXPECTED_OUTPUT_PATH = PROJECT_ROOT / "examples" / "expected_output.json"


@dataclass(frozen=True)
class FixtureBundle:
    """Paths and digest for a valid synthetic model, patch, and config."""

    config_path: Path
    model_path: Path
    patch_path: Path
    sha256: str


def write_onnx_model(
    path: Path,
    *,
    input_name: str = "patch",
    output_name: str = "logits",
    input_shape: list[int | str | None] | None = None,
    output_shape: list[int | str | None] | None = None,
    input_elem_type: int = TensorProto.FLOAT,
    output_elem_type: int = TensorProto.FLOAT,
    extra_input: bool = False,
    extra_output: bool = False,
    produce_nan: bool = False,
    dynamic_output_op: bool = False,
) -> tuple[Path, str]:
    """Build and serialize a deterministic tiny ONNX model for test scenarios."""
    in_shape: list[int | str | None] = [1, 3, 4, 4] if input_shape is None else list(input_shape)
    out_shape: list[int | str | None] = [1, 2] if output_shape is None else list(output_shape)

    weights = np.array(
        [
            [1.0, -0.5, 0.25],
            [-0.5, 1.0, 0.5],
        ],
        dtype=np.float32,
    )
    bias_vals = (
        np.array([np.nan, 0.25], dtype=np.float32)
        if produce_nan
        else np.array([-0.5, 0.25], dtype=np.float32)
    )

    in_channels = in_shape[1] if len(in_shape) >= 2 and isinstance(in_shape[1], int) else 3
    if in_channels != 3:
        weights = np.ones((2, in_channels), dtype=np.float32) * 0.25

    weight_init = numpy_helper.from_array(weights, name="fc_weight")
    bias_init = numpy_helper.from_array(bias_vals, name="fc_bias")

    inputs = [helper.make_tensor_value_info(input_name, input_elem_type, in_shape)]
    if extra_input:
        inputs.append(helper.make_tensor_value_info("extra_in", TensorProto.FLOAT, [1, 1]))

    outputs = [helper.make_tensor_value_info(output_name, output_elem_type, out_shape)]
    if extra_output:
        outputs.append(helper.make_tensor_value_info("extra_out", TensorProto.FLOAT, [1, 2]))

    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = [weight_init, bias_init]

    work_input = input_name
    if input_elem_type != TensorProto.FLOAT:
        nodes.append(
            helper.make_node("Cast", inputs=[input_name], outputs=["cast_in"], to=TensorProto.FLOAT)
        )
        work_input = "cast_in"

    nodes.append(helper.make_node("GlobalAveragePool", inputs=[work_input], outputs=["pooled"]))
    nodes.append(helper.make_node("Flatten", inputs=["pooled"], outputs=["flat"], axis=1))

    head_out = "raw_logits"
    if output_elem_type == TensorProto.FLOAT and not extra_output:
        head_out = output_name

    if isinstance(out_shape[-1], int) and out_shape[-1] != 2:
        custom_w = np.ones((out_shape[-1], in_channels), dtype=np.float32) * 0.25
        custom_b = np.zeros((out_shape[-1],), dtype=np.float32)
        initializers = [
            numpy_helper.from_array(custom_w, name="fc_weight"),
            numpy_helper.from_array(custom_b, name="fc_bias"),
        ]

    nodes.append(
        helper.make_node(
            "Gemm",
            inputs=["flat", "fc_weight", "fc_bias"],
            outputs=[head_out],
            transB=1,
        )
    )

    if dynamic_output_op:
        zero_const = numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="zero_thresh")
        initializers.append(zero_const)
        nodes.append(
            helper.make_node("Greater", inputs=[head_out, "zero_thresh"], outputs=["gt_mask"])
        )
        nodes.append(
            helper.make_node(
                "Compress",
                inputs=[head_out, "gt_mask"],
                outputs=[output_name],
                axis=1,
            )
        )
        # Re-route Gemm output to intermediate name when dynamic_output_op is enabled.
        nodes[-3].output[0] = "gemm_tmp"
        nodes[-2].input[0] = "gemm_tmp"
        nodes[-1].input[0] = "gemm_tmp"
    elif output_elem_type != TensorProto.FLOAT:
        nodes.append(
            helper.make_node("Cast", inputs=[head_out], outputs=[output_name], to=output_elem_type)
        )
    elif extra_output:
        nodes.append(helper.make_node("Identity", inputs=[head_out], outputs=[output_name]))
        nodes.append(helper.make_node("Identity", inputs=[head_out], outputs=["extra_out"]))

    graph = helper.make_graph(
        nodes=nodes,
        name="test_single_patch_model",
        inputs=inputs,
        outputs=outputs,
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="eo-models-single-patch-onnx-tests",
        producer_version="0.1.0",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 9
    raw = model.SerializeToString(deterministic=True)
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest().lower()


def make_valid_chw_patch() -> np.ndarray:
    """Create the exact (3, 4, 4) float32 CHW patch used by the example."""
    band0 = np.tile(np.array([0.25, 0.75], dtype=np.float32), 8).reshape(4, 4)
    band1 = np.tile(np.array([0.5, 1.5], dtype=np.float32), 8).reshape(4, 4)
    band2 = np.tile(np.array([0.0, 0.25, 0.25, 0.5], dtype=np.float32), 4).reshape(4, 4)
    return np.stack([band0, band1, band2], axis=0).astype(np.float32)


def load_example_config_dict() -> dict[str, Any]:
    """Load config.example.json as a mutable dictionary for mutation tests."""
    return dict(json.loads(EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8")))


@pytest.fixture
def valid_bundle(tmp_path: Path) -> FixtureBundle:
    """Create a fresh deterministic valid ONNX model, CHW .npy patch, and config copy."""
    config_path = tmp_path / "config.json"
    config_path.write_text(EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    model_path, sha256 = write_onnx_model(tmp_path / "model.onnx")
    patch_path = tmp_path / "patch.npy"
    np.save(patch_path, make_valid_chw_patch(), allow_pickle=False)
    return FixtureBundle(
        config_path=config_path,
        model_path=model_path,
        patch_path=patch_path,
        sha256=sha256,
    )
