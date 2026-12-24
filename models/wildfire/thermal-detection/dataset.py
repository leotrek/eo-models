"""Local NetCDF4 adapters for fixed product versions."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py  # type: ignore[import-untyped]
import numpy as np
from model import Float, Mask
from numpy.typing import NDArray
from pyproj import Proj


@dataclass
class Scene:
    bt: Float
    valid: Mask
    lon: Float
    lat: Float
    sensor: str
    time: str
    reference: NDArray[np.int8] | None = None

    def __post_init__(self) -> None:
        if not self.sensor or datetime.fromisoformat(self.time).tzinfo is None:
            raise ValueError("sensor and zoned timestamp required")
        for a in (self.lat, self.lon, self.reference):
            if a is not None and a.shape != self.valid.shape:
                raise ValueError("grid mismatch")
        self.valid = self.valid & (np.abs(self.lon) <= 180) & (np.abs(self.lat) <= 90)


def synthetic() -> Scene:
    y, x = np.indices((64, 64), dtype=np.float32)
    lw = 285 + x / 8 + y / 12
    mw = lw + 3 + np.random.default_rng(5).normal(size=x.shape).astype("f4")
    labels = np.zeros(x.shape, dtype=np.int8)
    labels[20, 20] = labels[45, 40] = 1
    mw[labels == 1] += 45
    valid = y >= 4
    mw[0, 0] = np.nan
    return Scene(
        np.stack([lw, mw]),
        valid,
        (5 + x / 500).astype("f4"),
        (44 - y / 500).astype("f4"),
        "synthetic",
        "2025-01-01T00:00:00Z",
        labels,
    )


def forest(path: Path) -> Scene:
    with h5py.File(path) as f:
        if (
            list(f["bands"][:]) != [b"L2", b"M0"]
            or f["brightness_temperature"].attrs["units"] != b"K"
        ):
            raise ValueError("expected FOREST L1C L2/M0 kelvin")
        bt = f["brightness_temperature"][:].astype("f4")
        flags = f["flags"]
        meanings = flags.attrs["flag_meanings"].decode().split()
        bits = dict(zip(meanings, flags.attrs["flag_values"], strict=True))
        reject = sum(
            int(bits[k])
            for k in (
                "OUTSIDE_BAND",
                "DEAD_PIXEL",
                "OUTSIDE_FRAME",
                "SATURATED",
                "NOISE",
                "CLOUD",
                "RADIOMETRIC_FAILURE",
                "DRIFTING_PIXEL",
            )
        )
        uncertainty = f["brightness_temperature_uncertainty"][:]
        valid = ((flags[:] & reject) == 0) & (uncertainty >= 0) & (uncertainty <= 2)
        return Scene(
            bt.transpose(2, 0, 1),
            valid.all(axis=2),
            f["lon"][:],
            f["lat"][:],
            f.attrs["sensor"].decode(),
            f.attrs["acquisition_time_start"].decode(),
        )


def unpack(var: Any) -> Float:
    return np.asarray(var[:] * var.attrs["scale_factor"] + var.attrs["add_offset"], dtype="f4")


def goes(directory: Path) -> Scene:
    """Read one G16 CONUS scan. FDCC is optional and used only for scoring."""
    bands = []
    reference = None
    grid = None
    for channel in (14, 7, None):
        pattern = f"*CMIPC-*C{channel:02}_*.nc" if channel else "*FDCC-*.nc"
        paths = list(directory.glob(pattern))
        if not paths and channel is None:
            break
        if len(paths) != 1:
            raise ValueError(f"expected exactly one {pattern}")
        with h5py.File(paths[0]) as f:
            time = f.attrs["time_coverage_start"].decode()
            x, y = unpack(f["x"]), unpack(f["y"])
            p = f["goes_imager_projection"].attrs
            height = p["perspective_point_height"].item()
            origin = p["longitude_of_projection_origin"].item()
            key = (time, x.tobytes(), y.tobytes(), height, origin)
            if f.attrs["platform_ID"] != b"G16" or (grid is not None and key != grid):
                raise ValueError("expected co-registered G16 scan")
            grid = key
            quality = f["DQF"][:]
            if quality.shape != (len(y), len(x)):
                raise ValueError("unexpected grid")
            if channel is None:
                reference = np.where(quality == 0, 1, np.where(quality == 1, 0, -1)).astype("i1")
                continue
            v = f["CMI"]
            if f["band_id"][:].item() != channel or v.attrs["units"] != b"K":
                raise ValueError("wrong ABI channel or units")
            lo, hi = v.attrs["valid_range"]
            raw = v[:]
            bands.append(np.where((quality == 0) & (raw >= lo) & (raw <= hi), unpack(v), np.nan))
    proj = Proj(proj="geos", h=height, lon_0=origin, sweep="x", ellps="GRS80")
    xx, yy = np.meshgrid(x.astype(float) * height, y.astype(float) * height)
    lon, lat = proj(xx, yy, inverse=True)
    bt = np.stack(bands).astype("f4")
    return Scene(
        bt,
        np.isfinite(bt).all(axis=0),
        lon.astype("f4"),
        lat.astype("f4"),
        "G16-ABI",
        time,
        reference,
    )
