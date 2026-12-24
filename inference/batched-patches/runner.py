"""Stream ordered classification results from a local patch manifest."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Annotated, Literal, Self, TextIO

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from eo_models.core.artifacts import sha256_file, verify_artifact

Name = Annotated[str, Field(pattern=r"\S")]
Array = NDArray[np.float32]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    version: PositiveInt = Field(le=1)


class Config(Contract):
    bands: list[Name]
    shape: tuple[PositiveInt, PositiveInt, PositiveInt]
    classes: Annotated[list[Name], Field(min_length=2)]
    output: Literal["logits", "probabilities"]
    scale: float
    offset: float
    nodata: float | None
    batch_size: PositiveInt

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if len(set(self.bands)) != len(self.bands) or len(self.bands) != self.shape[0]:
            raise ValueError("one unique band per channel required")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("duplicate class")
        return self


class Row(Contract):
    id: Name
    path: Name


class Stats(BaseModel):
    processed: int = 0
    failures: int = 0
    batches: int = 0
    peak_buffered_patches: int = 0
    elapsed_seconds: float = 0


def load_patch(root: Path, row: Row, c: Config, target: Array) -> None:
    relative = Path(row.path)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".npy":
        raise ValueError("expected a relative .npy path without traversal")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("patch outside manifest directory or not a file")
    patch = np.load(path, allow_pickle=False, mmap_mode="r")
    if not isinstance(patch, np.ndarray):
        patch.close()
        raise ValueError("expected a single NPY array")
    if patch.shape != c.shape or patch.dtype != np.float32:
        raise ValueError("expected float32 CHW matching configured shape")
    if not np.isfinite(patch).all() or (c.nodata is not None and np.any(patch == c.nodata)):
        raise ValueError("invalid or nodata pixel")
    with np.errstate(over="raise", invalid="raise"):
        np.multiply(patch, c.scale, out=target)
        target += c.offset
    if not np.isfinite(target).all():
        raise ValueError("nonfinite processed patch")


def validate_session(session: ort.InferenceSession, c: Config) -> None:
    (x,) = session.get_inputs()
    (y,) = session.get_outputs()
    for arg, tail in ((x, list(c.shape)), (y, [len(c.classes)])):
        if (
            arg.type != "tensor(float)"
            or not arg.shape
            or isinstance(arg.shape[0], int)
            or arg.shape[1:] != tail
        ):
            raise ValueError("expected dynamic batch float32 NCHW input and NK output")


def probabilities(values: Array, count: int, c: Config) -> Array:
    if (
        values.shape != (count, len(c.classes))
        or values.dtype != np.float32
        or not np.isfinite(values).all()
    ):
        raise ValueError("invalid model output")
    if c.output == "logits":
        exp = np.exp(values.astype(np.float64) - values.max(axis=1, keepdims=True))
        return np.asarray(exp / exp.sum(axis=1, keepdims=True), dtype=np.float32)
    if (
        np.any(values < 0)
        or np.any(values > 1)
        or not np.allclose(values.sum(axis=1), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError("invalid probabilities")
    return values


def stream(
    manifest: Path,
    dest: TextIO,
    session: ort.InferenceSession,
    c: Config,
    provenance: dict[str, str],
    stats: Stats,
) -> None:
    buffer = np.empty((c.batch_size, *c.shape), dtype=np.float32)
    seen: set[str] = set()
    ids: list[str] = []
    input_name = session.get_inputs()[0].name

    def flush() -> None:
        n = len(ids)
        scores = session.run(None, {input_name: buffer[:n]})[0]
        for key, p in zip(ids, probabilities(scores, n, c), strict=True):
            result = dict(
                version=1,
                id=key,
                classes=c.classes,
                probabilities=p.tolist(),
                label=c.classes[int(p.argmax())],
                **provenance,
            )
            print(json.dumps(result, allow_nan=False), file=dest)
        stats.processed += n
        stats.batches += 1
        ids.clear()

    root = manifest.parent.resolve()
    with manifest.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                row = Row.model_validate_json(line)
                if row.id in seen:
                    raise ValueError("duplicate ID")
                seen.add(row.id)
                load_patch(root, row, c, buffer[len(ids)])
            except (ValueError, OSError, FloatingPointError) as exc:
                raise ValueError(f"line {number}: {exc}") from exc
            ids.append(row.id)
            stats.peak_buffered_patches = max(stats.peak_buffered_patches, len(ids))
            if len(ids) == c.batch_size:
                flush()
    if ids:
        flush()
    if not seen:
        raise ValueError("empty manifest")


def run(manifest: Path, model: Path, sha256: str, config: Path, output: Path) -> Stats:
    stats = Stats()
    start = perf_counter()
    try:
        if os.path.lexists(output):
            raise FileExistsError(output)
        c = Config.model_validate_json(config.read_bytes())
        provenance = dict(
            model_sha256=verify_artifact(model, sha256),
            config_sha256=sha256_file(config),
            runtime_version=ort.__version__,
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(
            str(model), sess_options=options, providers=["CPUExecutionProvider"]
        )
        validate_session(session, c)
        with TemporaryDirectory(dir=output.parent) as stage:
            temporary = Path(stage) / "predictions.jsonl"
            with temporary.open("x", encoding="utf-8") as dest:
                stream(manifest, dest, session, c, provenance, stats)
            os.link(temporary, output)
    except BaseException:
        stats.failures = 1
        raise
    finally:
        stats.elapsed_seconds = perf_counter() - start
        print(stats.model_dump_json(), file=sys.stderr)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "model", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    try:
        run(**vars(parser.parse_args()))
    except Exception as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
