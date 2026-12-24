"""Generate an original CPU fixture."""

import argparse
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto, checker, helper

from eo_models.core.artifacts import sha256_file


def generate(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["patch"], ["mean"], axes=[1, 2, 3], keepdims=0),
            helper.make_node("Neg", ["mean"], ["negative"]),
            helper.make_node("Unsqueeze", ["negative"], ["negative_column"], axes=[1]),
            helper.make_node("Unsqueeze", ["mean"], ["positive_column"], axes=[1]),
            helper.make_node("Concat", ["negative_column", "positive_column"], ["scores"], axis=1),
        ],
        "mean-classifier",
        [helper.make_tensor_value_info("patch", TensorProto.FLOAT, ["N", 3, 4, 4])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["N", 2])],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 12)])
    checker.check_model(model)
    artifact = root / "classifier.onnx"
    artifact.write_bytes(model.SerializeToString())
    with (root / "manifest.jsonl").open("w", encoding="utf-8") as stream:
        for i, value in enumerate((-2, 1, -1, 2, 3)):
            name = f"{i}.npy"
            np.save(root / name, np.full((3, 4, 4), value, dtype=np.float32))
            print(json.dumps(dict(version=1, id=f"patch-{i}", path=name)), file=stream)
    print(sha256_file(artifact))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    generate(parser.parse_args().directory)
