"""Tests for strict JSON configuration loading and schema validation."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from conftest import EXAMPLE_CONFIG_PATH, load_example_config_dict

from single_patch_onnx.config import load_config, parse_config
from single_patch_onnx.errors import ConfigError


def test_load_example_config_valid() -> None:
    cfg = load_config(EXAMPLE_CONFIG_PATH)
    assert cfg.schema_version == "1.0"
    assert cfg.input.name == "patch"
    assert cfg.input.layout == "NCHW"
    assert cfg.input.dtype == "float32"
    assert cfg.input.shape == (1, 3, 4, 4)
    assert cfg.input.chw_shape == (3, 4, 4)
    assert cfg.input.band_order == ("B04", "B08", "B12")
    assert cfg.output.name == "logits"
    assert cfg.output.dtype == "float32"
    assert cfg.output.shape == (1, 2)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.update({"extra": 1}),
        lambda d: d.pop("output"),
        lambda d: d.update({"schema_version": "2.0"}),
        lambda d: d["input"].update({"extra": True}),
        lambda d: d["input"].update({"layout": "NHWC"}),
        lambda d: d["input"].update({"dtype": "float16"}),
        lambda d: d["input"].update({"shape": [2, 3, 4, 4]}),
        lambda d: d["input"].update({"shape": [1, 3, 4]}),
        lambda d: d["input"].update({"shape": [True, 3, 4, 4]}),
        lambda d: d["input"].update({"shape": [1, 3, 0, 4]}),
        lambda d: d["input"].update({"band_order": ["B04", "B08"]}),
        lambda d: d["input"].update({"band_order": ["B04", "B04", "B12"]}),
        lambda d: d["input"].update({"band_order": ["B04", "", "B12"]}),
        lambda d: d["input"].update({"name": " B04"}),
        lambda d: d["output"].update({"dtype": "float64"}),
        lambda d: d["output"].update({"shape": []}),
        lambda d: d["output"].update({"shape": [1, -2]}),
        lambda d: d["output"].update({"name": "patch"}),
    ],
)
def test_parse_config_rejects_invalid_variants(mutator: Any) -> None:
    data = copy.deepcopy(load_example_config_dict())
    mutator(data)
    with pytest.raises(ConfigError):
        parse_config(data)


def test_load_config_rejects_non_standard_json_constants(tmp_path: Path) -> None:
    bad = tmp_path / "nan_config.json"
    bad.write_text('{"schema_version": "1.0", "x": NaN}', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_load_config_rejects_missing_directory_and_uri(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.json")
    with pytest.raises(ConfigError):
        load_config(tmp_path)
    with pytest.raises(ConfigError):
        load_config("https://example.com/config.json")
    # Invalid JSON syntax
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(corrupt)
    # Non-dict JSON root
    arr = tmp_path / "list.json"
    arr.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(arr)
