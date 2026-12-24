"""Compare repeated Los Angeles runs with the same archived FIRMS and FRAP inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import shapely  # type: ignore[import-untyped]
from dataset import forest
from evaluate import nearest_distances
from shapely.geometry import shape  # type: ignore[import-untyped]
from visualize import plot_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing hotspots.geojson")
    parser.add_argument("--forest", type=Path, required=True, help="Los Angeles L1C NetCDF")
    parser.add_argument("--sources", type=Path, help="Directory with frap.json, N.csv and N20.csv")
    parser.add_argument("--out", type=Path, help="Defaults to RUN/comparison")
    args = parser.parse_args()
    run: Path = args.run
    out: Path = args.out or run / "comparison"
    raw: Path = args.sources or run / "comparison/sources"
    scene = forest(args.forest)
    if not scene.time.startswith("2025-01-09T09:13:32"):
        parser.error("this comparison uses the 9 January 2025 Los Angeles pass")
    out.mkdir(exist_ok=True, parents=True)
    features = json.loads((run / "hotspots.geojson").read_text())["features"]
    if not features or any(p["properties"]["time"] != scene.time for p in features):
        raise ValueError("expected nonempty detections from the specified FOREST scene")
    xy = np.array([p["geometry"]["coordinates"] for p in features])
    polys = {
        p["properties"]["FIRE_NAME"].title(): shapely.make_valid(shape(p["geometry"]))
        for p in json.loads((raw / "frap.json").read_text())["features"]
    }
    inside = {k: shapely.intersects_xy(p, *xy.T) for k, p in polys.items()}

    passes = []
    dist = []
    for sat, time in [("N", "09:07"), ("N20", "09:30")]:
        with (raw / (sat + ".csv")).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        rows = [
            r
            for r in rows
            if r["type"] == "0"
            and r["confidence"] in ("n", "h")
            and r["acquire_time"] == f"2025-01-09 {time}:00"
        ]
        v = np.array([[float(r["longitude"]), float(r["latitude"])] for r in rows])
        passes.append(v)
        forward, reverse = nearest_distances(xy, v)
        dist.append(forward)
        for name, poly in polys.items():
            mask = shapely.intersects_xy(poly, *v.T)
            print(name, time, int((mask & (reverse <= 500)).sum()), "of", int(mask.sum()))
    near = np.min(dist, axis=0)
    print("thresholds", [(t, int((near <= t).sum())) for t in (250, 375, 500, 750, 1000)])
    print("passes", [(len(v), int((d <= 500).sum())) for v, d in zip(passes, dist, strict=True)])
    print("inside", [(k, int(m.sum()), int((m & (near <= 500)).sum())) for k, m in inside.items()])
    with (out / "matches.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "latitude",
                "longitude",
                "score",
                "final_perimeter",
                "snpp_m",
                "noaa20_m",
                "within_500m",
                "firms_url",
            ]
        )
        for i, (lon, lat) in enumerate(xy):
            prop = features[i]["properties"]
            w.writerow(
                [
                    lat,
                    lon,
                    prop["confidence"],
                    next((k for k, m in inside.items() if m[i]), "Outside"),
                    round(dist[0][i], 2),
                    round(dist[1][i], 2),
                    near[i] <= 500,
                    prop.get("firms_url", ""),
                ]
            )
    print("nearest median and max", np.median(near), np.max(near))

    plot_comparison(out, scene, xy, passes, polys, inside, near)


if __name__ == "__main__":
    main()
