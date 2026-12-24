# Contextual thermal wildfire detection

[Issue #5](https://github.com/leotrek/eo-models/issues/5) provides a CPU research
baseline for locating anomalously hot pixels. See the [method card](model-card.md)
before interpreting detections. No weights, training step or sibling checkout is required.

## Offline example

From this directory, install once with Python 3.11+ and run locally.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-inference.txt
python predict.py --out results/synthetic/local
python -m pip install -r requirements-test.txt
python -m pytest -q tests
```

With no input, the generator uses seed 5, a sloping background, noise, a masked strip
and two injected hotspots. Both are detected in [the recorded run](results/synthetic/report.json).
This is a software check only. Tested on macOS ARM64 with Python 3.13.5, NumPy 2.5.5,
SciPy 1.18.1, h5py 3.16.0 and pyproj 3.8.0. Other platforms and flight hardware
remain untested. No accelerator dependencies are needed.

## Public evaluation

Download the fixed [NOAA GOES-16 scan](https://registry.opendata.aws/noaa-goes/)
without credentials. Only the download step needs a network connection.

```sh
mkdir -p data/goes
while read -r url; do curl -fsSL "$url" -o "data/goes/${url##*/}" || exit 1; done < goes-urls.txt
(cd data/goes && shasum -a 256 -c ../../goes-sha256.txt)
python predict.py --goes data/goes --out results/goes16/local
```

Supply exactly one each of G16 ABI CMIPC channels 14 and 7 per directory.
An optional matching FDCC file enables evaluation. Its labels never enter inference.
The loader checks scan start, platform and grid. See [dataset metadata](dataset.yaml)
and [recorded results](results/goes16/report.json).

## Optional local OroraTech run

Use an authorized FOREST L1C v1.3.0 NetCDF4 file. The Marseille example uses the
native swath with per-pixel coordinates and quality flags. The separate gridded LST
and GeoTIFF products are unnecessary.

```sh
samples=../../../datasets/thermal/ororatech/data
python predict.py --forest "$samples"/sample1_marseille_day/L1/*.nc4 --out results/ororatech/marseille_day
python predict.py --forest "$samples"/sample2_marseille_night/L1/*.nc4 --out results/ororatech/marseille_night
python predict.py --forest "$samples"/sample4_los_angeles_night/L1/*.nc4 --out results/ororatech/los_angeles_night
```

Choose the command for each available sample. The same thresholds are used
across passes. Nighttime performance is unvalidated. Compare world coordinates
because the native swath grids differ. Use a new run directory for changed
parameters to keep predictions and their comparisons together.

## Optional Los Angeles comparison

Install plotting dependencies only for this step. The [results guide](results/README.md)
describes the archived inputs, layout and how to reproduce the comparison.

```sh
python -m pip install -r requirements-comparison.txt
python compare.py results/ororatech/los_angeles_night --forest "$samples"/sample4_los_angeles_night/L1/*.nc4
```

## Interface

- `model.detect(bt, valid, Config())` accepts float32 CHW kelvin brightness
  temperatures in LWIR, MWIR order and an aligned boolean HW mask (true usable).
  The returned float32 HW array retains the input grid. NaN marks abstention,
  zero marks background and positive values indicate candidates.
- Pass `--config settings.json` with partial overrides such as
  `{"window": 21, "neighbors": 80, "sigma": 4}`. See the card for all defaults.
  The source artifact `model.py` imports independently with NumPy and SciPy.
  Its SHA-256 covers the default detector. Keep the emitted effective config
  alongside predictions from customized runs.
- Standard output is a JSON report. With `--out DIR`, the command writes
  the same report to `report.json`,
  `scores.npz` (scores, lon, lat, scene start time, sensor, config),
  `hotspots.geojson` (WGS84 points, zero-based row and column, confidence,
  sensor, start time and thresholds) and `benchmark.json`. Use a fresh directory
  to retain previous runs. Set `--runs N` for repeated timing after one warmup.
- `predict.evaluate(scores, labels)` uses aligned int8 labels 1, 0 and -1
  for reference fire, clear negative and unknown. Empty denominators yield null.

With the foundation CLI installed, verify the recorded default run from this directory.

```sh
eo-models model validate metadata.yaml
eo-models dataset validate dataset.yaml
eo-models benchmark validate results/goes16/benchmark.json
eo-models artifact verify model.py --sha256 "$(awk '/sha256:/ {print $2}' metadata.yaml)"
```

## Review candidates in NASA FIRMS

Open `firms.md` in the output directory with Markdown preview. Each real
candidate has a day link and a seven-day link ending on the UTC scene date.
The JSON report includes `firms_url` and `firms_week_url` for the highest
score (first in row order on ties). GeoJSON includes both fields per point.
Synthetic and empty results have no external links.

Links request Advanced Mode, VIIRS S-NPP/NOAA-20/NOAA-21, MODIS Aqua/Terra
and static thermal anomaly detections over the Earth background at zoom 14.
The pixel is at the map center. Check individual overpass times against the
scene timestamp. A nearby detection on a different day can indicate persistent
heat. It cannot confirm wildfire at acquisition time. Links are generated
offline. Opening them loads NASA's map for the selected area.
