"""Portable contextual detector. No learned parameters or external weights."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter  # type: ignore[import-untyped]

Float = NDArray[np.float32]
Mask = NDArray[np.bool_]


@dataclass(frozen=True)
class Config:
    window: int = 15
    neighbors: int = 40
    mwir_k: float = 310
    contrast_k: float = 10
    sigma: float = 3
    floor_k: float = 2

    def __post_init__(self) -> None:
        if any(type(x) is not int for x in (self.window, self.neighbors)):
            raise ValueError("integer window and neighbor count required")
        if (
            self.window % 2 != 1
            or not 3 <= self.window <= 101
            or not 2 <= self.neighbors < self.window**2
        ):
            raise ValueError("invalid neighborhood")
        if any(not isfinite(x) or x <= 0 for x in vars(self).values()):
            raise ValueError("thresholds must be positive finite numbers")


def detect(bt: Float, valid: Mask, config: Config = Config()) -> Float:
    """Return heuristic confidence, zero for rejected pixels and NaN for abstentions."""
    if (
        bt.ndim != 3
        or bt.shape[0] != 2
        or bt.shape[1:] != valid.shape
        or bt.dtype != np.float32
        or valid.dtype != bool
        or not bt.size
    ):
        raise ValueError("expected float32 [LWIR, MWIR] and matching boolean mask")
    lw, mw = bt
    good = valid & np.isfinite(bt).all(axis=0) & (bt > 0).all(axis=0)
    delta = np.where(good, mw, 0) - np.where(good, lw, 0)
    candidates = good & (mw >= config.mwir_k) & (delta >= config.contrast_k)
    # Exclude potential fires from background statistics to limit self-masking.
    background = good & ~candidates

    def total(a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(
            uniform_filter(a, config.window, mode="constant") * config.window**2, dtype=np.float64
        )

    count = np.rint(total(background.astype(float)))
    supported = good & (count - background.astype(int) >= config.neighbors)
    indices = np.where(supported & candidates)
    result = np.where(supported, 0, np.nan).astype(np.float32)
    if not indices[0].size:
        return result
    n = count[indices]

    def deviation(values: Float) -> NDArray[np.float64]:
        a = np.where(background, values, 0).astype(np.float64)
        mean = total(a)[indices] / n
        var = total(a * a)[indices] / n - mean**2
        return np.asarray(
            (values[indices] - mean) / np.sqrt(np.maximum(var, config.floor_k**2)), dtype=np.float64
        )

    z = np.minimum(deviation(mw), deviation(delta))
    result[indices] = np.where(z >= config.sigma, z / (np.maximum(z, 0) + config.sigma), 0)
    return result
