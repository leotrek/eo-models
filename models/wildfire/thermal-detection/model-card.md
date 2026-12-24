# Thermal context v1.0.0

## Intended use and configuration

Screen daytime thermal imagery for candidate pixels requiring review. Industrial
heat, bare surfaces, cloud edges, reflected sunlight and glint can mimic fire.
Small or obscured fires may be missed. Do not use for unattended emergency alerts.

A local background accounts for temperature gradients without fitting weights.
The default absolute gates are MWIR ≥ 310 K and MWIR minus LWIR ≥ 10 K.
Exclude pixels meeting both gates from the background to reduce self-masking.
Within a clipped 15 × 15 window require 40 other usable background pixels.
For each candidate compute deviations of MWIR and the band difference from
their respective means, divided by population standard deviations floored at
2 K. The floor limits amplification over uniform surfaces. Require the smaller
deviation z to reach 3. The heuristic confidence z/(z+3) is uncalibrated.
Configuration fields are window, neighbors, mwir_k, contrast_k, sigma and floor_k.
These are fixed research assumptions. Revalidate before changing sensor or season.

## Observation handling

- NOAA ABI C14 (~11.2 µm) and C07 (~3.9 µm) sample different atmospheric
  windows at nominal 2 km nadir resolution. CMIP already supplies brightness
  temperatures. Apply packed scale and offset once, reject out-of-range values
  and all nonzero DQF, including out-of-range measurements that may be fires.
  Convert fixed-grid angles to longitude and latitude with the geostationary
  projection. CMI DQF alone does not screen clouds. Cloud exclusions in the
  reference affect evaluation only.
- FOREST F002-IR1 L2 and M0 have scene-reported centers of 11.5 and 3.816 µm
  and bandwidths of 1.804 and 0.77 µm. Use the approximately 200 m native
  geolocated sample and calibrated kelvin temperatures without rescaling.
  Reject cloud, saturation, noise, dead or drifting pixels, radiometric failures,
  outside-frame/band flags and missing or out-of-range uncertainty (0–2 K).
  Ignore provider fire flags. No spectral harmonization is applied.
- Both paths reject nonfinite or nonpositive temperatures and invalid coordinates.
  Times represent scene start. Missing support produces abstentions. Large
  sustained hot regions can remove too much background. Whole-scene operations
  require memory proportional to pixel count.

## Evaluation and resource use

The fixed defaults were evaluated without fitting on the 27 February 2024
21:01 UTC CONUS scan. Use the independently produced NOAA FDCC DQF definitions
in the source NetCDF header. Code 0 identifies good fire pixels and 1 identifies
good fire-free land. All other codes and detector abstentions are excluded.
Tolerance is zero pixels within the same scan. This measures product agreement.
Both algorithms use ABI observations, so sensor errors can be shared. No
independent ground survey, cross-season study or multi-scene validation was run.

Of 204 candidates, 152 matched, 31 disagreed and 21 lacked a usable reference.
There were 73 false negatives and 639,569 true negatives. Another 12 reference
positives were unscored. Conditional precision was 83.1%, recall 67.6%, F1 74.5%
and false-positive rate FP/(FP+TN) 0.00485%. Including unscored positives in
the recall denominator gives 152/237 (64.1%). See [full report](results/goes16/report.json).

The [CPU benchmark](results/goes16/benchmark.json) recorded 95.1 ms median detector
time and 401,014,784 bytes peak process RSS for the 1500 × 2500 scan.
One warmup preceded five timed calls with default thread settings. Loading and
export are excluded from latency. Peak RSS includes loading through detection.
The 2,841-byte source size excludes dependencies, I/O and evaluation code.

## Provenance and rights

Original code and synthetic generator use Apache-2.0. No third-party weights.
Source observations and reference are NOAA GOES-16 ABI L2 CMIPC and FDCC
via [NOAA Open Data Dissemination](https://registry.opendata.aws/noaa-goes/).
NOAA requests attribution. Results are derived by this project without endorsement.
See the [ABI instrument overview](https://www.goes-r.gov/spacesegment/abi.html).
For FOREST see OroraTech Level-1C Product User Guide v1.3.0 and the supplied
product metadata. Data use is contract-specific. Imagery, guides and local
predictions are excluded from distribution.
