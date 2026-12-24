# Thermal detection results

| Directory | Contents | Git visibility |
| --- | --- | --- |
| [synthetic](synthetic/report.json) | Recorded deterministic example | Public record |
| [goes16](goes16/report.json) | Public GOES scan and [CPU benchmark](goes16/benchmark.json) | Public records |
| `synthetic/local/`, `goes16/local/` | Fresh runs of the documented examples | Ignored |
| `ororatech/marseille_day/`, `ororatech/marseille_night/` | Marseille passes | Ignored |
| `ororatech/los_angeles_night/` | Los Angeles pass and comparison | Ignored |

[Prediction commands](../README.md) write a report, timing record, score grid,
GeoJSON and FIRMS review into each run directory. Keep original scenes in
the dataset directory. Local outputs and archived inputs stay off Git.
The archived public records preserve earlier timings. Reruns vary by machine.

## Los Angeles reference inputs

The [comparison command](../README.md#optional-los-angeles-comparison) reads
`hotspots.geojson` in the selected run and writes `comparison/matches.csv`,
`comparison/comparison.png` and `comparison/comparison.pdf`. The two panels
use the January 9, 2025 Palisades and Eaton study areas. It requires the
corresponding FOREST file and three local files in `comparison/sources/`.
To reuse references from a different run, supply `--sources DIR`.
To preserve the original comparison, supply `--out DIR`.

- Save [NASA FIRMS S-NPP](https://firms.modaps.eosdis.nasa.gov/api/identify/csv/VIIRS_SNPP/N/2025-01-09..2025-01-09/-118.33,34.15,0.5/) as `N.csv` and
  [NOAA-20](https://firms.modaps.eosdis.nasa.gov/api/identify/csv/VIIRS_NOAA20/N20/2025-01-09..2025-01-09/-118.33,34.15,0.5/) as `N20.csv`.
- Save the [CAL FIRE FRAP GeoJSON](https://services.arcgis.com/V6ZHFr6zdgNZuVG0/ArcGIS/rest/services/California_Fire_Perimeters/FeatureServer/0/query?where=YEAR_%3D2025%20AND%20FIRE_NAME%20IN%20%28%27PALISADES%27%2C%27EATON%27%29&outFields=FIRE_NAME%2CGIS_ACRES%2CYEAR_%2CAGENCY%2CINC_NUM&outSR=4326&f=geojson) as `frap.json`.

Compare nominal and high confidence Type 0 detections at 09:07 and 09:30 UTC
with WGS84 candidate centers. The 500 m proximity test allows shared neighbors.
Final perimeters can include later growth. Neither measure establishes accuracy.
