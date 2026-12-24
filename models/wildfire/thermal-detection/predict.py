"""Run a local scene and optionally export native-grid scores and GeoJSON."""

import argparse
import hashlib
import json
import platform
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter

import model
import numpy as np
import scipy  # type: ignore[import-untyped]
from dataset import Scene, forest, goes, synthetic
from model import Config, Float, detect
from numpy.typing import NDArray


def evaluate(scores: Float, labels: NDArray[np.int8]) -> dict[str, int | float | None]:
    if labels.shape != scores.shape or not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError("expected aligned -1/0/1 reference")
    known = np.isfinite(scores) & (labels >= 0)
    pred = scores[known] > 0
    fire = labels[known] == 1
    tp = int((pred & fire).sum())
    fp = int((pred & ~fire).sum())
    fn = int((~pred & fire).sum())
    tn = int((~pred & ~fire).sum())
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        excluded=int((~known).sum()),
        missed_coverage_positive=int(((labels == 1) & ~known).sum()),
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        false_alarm_rate=fp / (tn + fp) if tn + fp else None,
    )


def firms_links(scene: Scene, row: int, col: int) -> dict[str, str]:
    """Build NASA map links locally for a real pixel, using the UTC scene date."""
    if scene.sensor == "synthetic":
        return {}
    day = datetime.fromisoformat(scene.time).astimezone(UTC).date()
    start = day - timedelta(days=6)
    lon, lat = scene.lon[row, col], scene.lat[row, col]
    layers = (
        "sta_detections,fires_viirs_snpp,fires_viirs_noaa20,fires_viirs_noaa21,"
        "fires_modis_aqua,fires_modis_terra,earth"
    )
    base = "https://firms.modaps.eosdis.nasa.gov/map/#m:advanced;d:"
    view = f";l:{layers};@{lon:.6f},{lat:.6f},14.00z"
    return {
        "firms_url": f"{base}{day}{view}",
        "firms_week_url": f"{base}{start}..{day},{day}{view}",
    }


def strongest_links(scene: Scene, scores: Float) -> dict[str, str]:
    if not np.any(scores > 0):
        return {}
    row, col = np.unravel_index(np.nanargmax(scores), scores.shape)
    return firms_links(scene, int(row), int(col))


def export(scene: Scene, scores: Float, config: Config, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    features = []
    review = [
        "# NASA FIRMS review",
        "",
        f"Scene start {scene.time}",
        "",
        "Each link centers the map on a candidate pixel. Compare overpass times in UTC.",
        "The week includes the acquisition day and the preceding six days.",
        "",
        "| Row | Column | Latitude | Longitude | Score | FIRMS |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row, col in zip(*np.where(scores > 0), strict=True):
        point = [float(scene.lon[row, col]), float(scene.lat[row, col])]
        links = firms_links(scene, int(row), int(col))
        if links:
            review.append(
                f"| {row} | {col} | {point[1]:.6f} | {point[0]:.6f} | {scores[row, col]:.3f} "
                f"| [Day]({links['firms_url']}) · [Week]({links['firms_week_url']}) |"
            )
        features.append(
            dict(
                type="Feature",
                geometry=dict(type="Point", coordinates=point),
                properties=dict(
                    row=int(row),
                    column=int(col),
                    sensor=scene.sensor,
                    time=scene.time,
                    confidence=float(scores[row, col]),
                    thresholds=vars(config),
                    **links,
                ),
            )
        )
    data = json.dumps(dict(type="FeatureCollection", features=features), allow_nan=False)
    (directory / "hotspots.geojson").write_text(data)
    if not features or scene.sensor == "synthetic":
        review = ["No real hotspot candidates for FIRMS review."]
    (directory / "firms.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    np.savez_compressed(
        directory / "scores.npz",
        scores=scores,
        lon=scene.lon,
        lat=scene.lat,
        time=scene.time,
        sensor=scene.sensor,
        config=json.dumps(vars(config)),
    )


def peak_bytes() -> int | None:
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
        1 if sys.platform == "darwin" else 1024
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--forest", type=Path)
    source.add_argument("--goes", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    cfg = Config(**json.loads(args.config.read_text())) if args.config else Config()
    scene = forest(args.forest) if args.forest else goes(args.goes) if args.goes else synthetic()
    scores = detect(scene.bt, scene.valid, cfg)
    elapsed = []
    for _ in range(args.runs):
        start = perf_counter()
        scores = detect(scene.bt, scene.valid, cfg)
        elapsed.append((perf_counter() - start) * 1000)
    peak = peak_bytes()
    artifact = Path(model.__file__).read_bytes()
    benchmark = dict(
        schema_version="1.0",
        model_identifier="wildfire.thermal-context",
        model_version="1.0.0",
        artifact_sha256=hashlib.sha256(artifact).hexdigest(),
        gpu=None,
        available_memory_bytes=None,
        hardware_identifier=platform.machine() + " CPU",
        cpu_architecture=platform.machine(),
        cpu_model=platform.processor() or None,
        operating_system=platform.platform(),
        backend="scipy",
        backend_version=scipy.__version__,
        precision="float32",
        input_shape=[1, *scene.bt.shape],
        input_layout="NCHW",
        batch_axis=0,
        batch_size=1,
        threads={"environment": {}},
        warmup_iterations=1,
        measured_iterations=args.runs,
        mean_latency_ms=float(np.mean(elapsed)),
        median_latency_ms=float(np.median(elapsed)),
        p95_latency_ms=float(np.percentile(elapsed, 95)),
        peak_process_memory_bytes=peak,
        methodology="One CPU scene per call, CHW after removing batch axis. Wall time excludes IO. "
        "Process high-water RSS includes loading and warmup.",
        timestamp=datetime.now(UTC).isoformat(),
    )
    report = dict(
        sensor=scene.sensor,
        time=scene.time,
        config=vars(cfg),
        method_bytes=len(artifact),
        scored=int(np.isfinite(scores).sum()),
        hotspots=int((scores > 0).sum()),
        metrics=evaluate(scores, scene.reference) if scene.reference is not None else None,
        python=platform.python_version(),
        numpy=np.__version__,
        benchmark=benchmark,
        **strongest_links(scene, scores),
    )
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        export(scene, scores, cfg, args.out)
        (args.out / "benchmark.json").write_text(json.dumps(benchmark, indent=2) + "\n")
        (args.out / "report.json").write_text(serialized + "\n")
    print(serialized)


if __name__ == "__main__":
    main()
