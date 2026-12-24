# OroraTech thermal observations

For optional local testing, extract each available sample under this directory.
Git ignores `data/`. All samples are subject to the provider agreement.

| Local directory | Start (UTC) | Level-2 directory |
| --- | --- | --- |
| `data/sample4_los_angeles_night/` | 2025-01-09 09:13:32 | `L2-LST/` |
| `data/sample2_marseille_night/` | 2025-04-18 01:04:12 | `L2-LST/` |
| `data/sample1_marseille_day/` | 2025-04-18 14:02:26 | `L2 - LST/` |

All acquisitions include Level-1C brightness temperatures
(`L1/`, GeoTIFF band 1 LWIR, band 2 MWIR, both in kelvin) and Level-2 land
surface temperature and cloud data. The grids differ. Align
the cloud mask with nearest-neighbor resampling before using it with Level-1C.
The trigger GeoJSON describes the acquisition footprint and provides no
verified wildfire labels.
