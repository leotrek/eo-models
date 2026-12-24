"""Module entrypoint for `python -m single_patch_onnx`."""

from __future__ import annotations

from single_patch_onnx.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
