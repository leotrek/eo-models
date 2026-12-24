"""Command-line interface for validated CPU single-patch ONNX inference."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from single_patch_onnx.errors import ExitCode, SinglePatchError
from single_patch_onnx.runner import run_inference


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="single-patch-onnx",
        description="Run validated single-patch CPU ONNX inference on one CHW .npy patch.",
    )
    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Path to local ONNX model file.",
    )
    parser.add_argument(
        "--sha256",
        required=True,
        type=str,
        help="Expected 64-character hexadecimal SHA-256 digest of the ONNX model.",
    )
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to strict JSON inference configuration file.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to numeric CHW .npy input patch.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path to strict JSON output file.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing output file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI inference and return a deterministic exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        run_inference(
            model_path=args.model,
            expected_sha256=args.sha256,
            config_path=args.config,
            input_path=args.input,
            output_path=args.output,
            overwrite=args.overwrite,
        )
    except SinglePatchError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return int(exc.exit_code)
    print(f"Wrote validated inference output to {args.output}")
    return int(ExitCode.SUCCESS)


if __name__ == "__main__":
    raise SystemExit(main())
