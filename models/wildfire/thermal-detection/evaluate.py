"""Nearest-center agreement in both directions, with bounded pairwise storage."""

import numpy as np
from numpy.typing import NDArray
from pyproj import Geod

Coordinates = NDArray[np.float64]


def nearest_distances(
    candidates: Coordinates, reference: Coordinates
) -> tuple[Coordinates, Coordinates]:
    """Return WGS84 distances in meters for two nonempty (longitude, latitude) tables."""
    for points in (candidates, reference):
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or not len(points)
            or not np.isfinite(points).all()
            or (np.abs(points) > [180, 90]).any()
        ):
            raise ValueError("expected nonempty WGS84 longitude/latitude pairs")
    geod = Geod(ellps="WGS84")
    forward = np.full(len(candidates), np.inf)
    reverse = np.full(len(reference), np.inf)
    step = 512
    for i in range(0, len(candidates), step):
        left = candidates[i : i + step]
        for j in range(0, len(reference), step):
            right = reference[j : j + step]
            x, y = np.broadcast_arrays(left[:, 0, None], right[:, 0])
            a, b = np.broadcast_arrays(left[:, 1, None], right[:, 1])
            distances = geod.inv(x, a, y, b)[2]
            forward[i : i + step] = np.minimum(forward[i : i + step], distances.min(axis=1))
            reverse[j : j + step] = np.minimum(reverse[j : j + step], distances.min(axis=0))
    return forward, reverse
