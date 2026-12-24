"""End-to-end CLI and example fixture verification tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import EXPECTED_OUTPUT_PATH, PROJECT_ROOT, FixtureBundle

from single_patch_onnx.cli import main
from single_patch_onnx.errors import ExitCode


def test_cli_end_to_end_and_overwrite(tmp_path: Path, valid_bundle: FixtureBundle) -> None:
    out_path = tmp_path / "cli_out.json"
    argv = [
        "--model",
        str(valid_bundle.model_path),
        "--sha256",
        valid_bundle.sha256,
        "--config",
        str(valid_bundle.config_path),
        "--input",
        str(valid_bundle.patch_path),
        "--output",
        str(out_path),
    ]
    assert main(argv) == int(ExitCode.SUCCESS)
    expected = json.loads(EXPECTED_OUTPUT_PATH.read_text(encoding="utf-8"))
    actual = json.loads(out_path.read_text(encoding="utf-8"))
    assert actual["output"] == expected["output"]

    # Refusing overwrite returns ExitCode.OUTPUT_ERROR and leaves file intact.
    out_path.write_text('{"keep": 1}\n', encoding="utf-8")
    assert main(argv) == int(ExitCode.OUTPUT_ERROR)
    assert out_path.read_text(encoding="utf-8") == '{"keep": 1}\n'

    # Explicit --overwrite replaces file.
    assert main([*argv, "--overwrite"]) == int(ExitCode.SUCCESS)
    assert json.loads(out_path.read_text(encoding="utf-8"))["output"] == expected["output"]


def test_cli_exit_codes_for_validation_failures(
    tmp_path: Path, valid_bundle: FixtureBundle
) -> None:
    out_path = tmp_path / "unused.json"

    # Config error -> 2
    bad_cfg = tmp_path / "bad_cfg.json"
    bad_cfg.write_text("{}", encoding="utf-8")
    assert main(
        [
            "--model",
            str(valid_bundle.model_path),
            "--sha256",
            valid_bundle.sha256,
            "--config",
            str(bad_cfg),
            "--input",
            str(valid_bundle.patch_path),
            "--output",
            str(out_path),
        ]
    ) == int(ExitCode.CONFIG_ERROR)

    # Checksum error -> 4
    assert main(
        [
            "--model",
            str(valid_bundle.model_path),
            "--sha256",
            "0" * 64,
            "--config",
            str(valid_bundle.config_path),
            "--input",
            str(valid_bundle.patch_path),
            "--output",
            str(out_path),
        ]
    ) == int(ExitCode.CHECKSUM_ERROR)

    # Input error -> 3
    bad_patch = tmp_path / "bad_patch.npy"
    np.save(bad_patch, np.zeros((3, 5, 5), dtype=np.float32), allow_pickle=False)
    assert main(
        [
            "--model",
            str(valid_bundle.model_path),
            "--sha256",
            valid_bundle.sha256,
            "--config",
            str(valid_bundle.config_path),
            "--input",
            str(bad_patch),
            "--output",
            str(out_path),
        ]
    ) == int(ExitCode.INPUT_ERROR)


def test_example_generate_fixtures_verify_subprocess() -> None:
    script = PROJECT_ROOT / "examples" / "generate_fixtures.py"
    result = subprocess.run(
        [sys.executable, str(script), "--verify"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stderr={result.stderr}\nstdout={result.stdout}"
    assert "Verified single-patch ONNX inference" in result.stdout


@pytest.mark.parametrize("source", ["model_path", "config_path", "patch_path"])
@pytest.mark.parametrize("alias", ["direct", "hardlink", "symlink"])
def test_overwrite_preserves_sources(
    tmp_path: Path, valid_bundle: FixtureBundle, source: str, alias: str
) -> None:
    original: Path = getattr(valid_bundle, source)
    before = original.read_bytes()
    target = tmp_path / "alias.json"
    if alias == "direct":
        target = original
    elif alias == "hardlink":
        target.hardlink_to(original)
    else:
        try:
            target.symlink_to(original)
        except OSError as exc:
            pytest.skip(f"Symlinks unavailable: {exc}")

    result = main(
        [
            "--model",
            str(valid_bundle.model_path),
            "--sha256",
            valid_bundle.sha256,
            "--config",
            str(valid_bundle.config_path),
            "--input",
            str(valid_bundle.patch_path),
            "--output",
            str(target),
            "--overwrite",
        ]
    )
    assert result == ExitCode.OUTPUT_ERROR
    assert target.samefile(original)
    assert original.read_bytes() == before
