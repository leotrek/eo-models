"""Render a two-panel Los Angeles comparison with the native LWIR background."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from dataset import Scene
from evaluate import Coordinates
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from model import Mask
from scipy.spatial import cKDTree  # type: ignore[import-untyped]


def plot_comparison(
    out: Path,
    scene: Scene,
    xy: Coordinates,
    passes: list[Coordinates],
    polys: dict[str, Any],
    inside: dict[str, Mask],
    near: Coordinates,
) -> None:
    plt.switch_backend("Agg")
    lon, lat, lw = scene.lon, scene.lat, scene.bt[0]
    covered = np.any(list(inside.values()), axis=0)
    bg = "#0b1621"
    white = "#f3f6f7"
    muted = "#adc2d4"
    gold = "#ffb44c"
    teal = "#49e4e6"
    fig = plt.figure(figsize=(15, 9), facecolor=bg)

    def label(
        x: float, y: float, t: str, size: int, color: str = white, bold: bool = False
    ) -> None:
        fig.text(
            x, y, t, fontsize=size, color=color, weight="bold" if bold else "normal", va="center"
        )

    label(
        0.046, 0.95, "LOS ANGELES COUNTY     /     09 JAN 2025     /     01:13 PST", 11, teal, True
    )
    label(0.046, 0.89, "Where the satellite detections agree", 26, white, True)
    label(
        0.046,
        0.837,
        f"{int((near <= 500).sum())} of {len(xy)} candidates within 500 m of VIIRS.   •   "
        f"{int(covered.sum())} inside final fire boundaries.",
        14,
        muted,
    )
    handles = [
        Line2D([], [], marker="o", ms=6, mfc=gold, mec=bg, ls="", label="OroraTech   09:13 UTC"),
        Line2D(
            [],
            [],
            marker="o",
            ms=9,
            mfc="none",
            mec=teal,
            ls="",
            label="NASA VIIRS   09:07 + 09:30 UTC",
        ),
        Line2D([], [], lw=1.6, color=white, label="CAL FIRE   final perimeter"),
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.038, 0.78),
        ncol=3,
        fontsize=12,
        frameon=False,
        labelcolor=white,
    )
    cmap = LinearSegmentedColormap.from_list("lw", ["#101f2c", "#243849", "#435566"])
    for j, (name, x, y) in enumerate(
        [("Palisades", -118.593, 34.080), ("Eaton", -118.088, 34.200)]
    ):
        left = 0.046 + 0.475 * j
        ax = fig.add_axes((left, 0.17, 0.434, 0.485), facecolor="#132535")
        dx = 0.116
        dy = 0.065

        def within(
            x0: Any, y0: Any, x: float = x, y: float = y, dx: float = dx, dy: float = dy
        ) -> Any:
            return (abs(x0 - x) < dx + 0.004) & (abs(y0 - y) < dy + 0.004)

        m = within(lon, lat) & np.isfinite(lw)
        xx, yy = np.meshgrid(np.linspace(x - dx, x + dx, 700), np.linspace(y - dy, y + dy, 470))
        tree = cKDTree(np.c_[lon[m] * 0.828, lat[m]])
        dst, idx = tree.query(np.c_[xx.ravel() * 0.828, yy.ravel()])
        layer = lw[m][idx]
        layer[dst > 0.003] = np.nan
        ax.imshow(
            layer.reshape(xx.shape),
            origin="lower",
            extent=(x - dx, x + dx, y - dy, y + dy),
            aspect=1 / 0.828,
            cmap=cmap,
            vmin=265,
            vmax=299,
        )

        def draw(poly: Any, ax: Any = ax) -> None:
            if poly.geom_type == "Polygon":
                for ring in [poly.exterior, *poly.interiors]:
                    ax.plot(*ring.xy, color=white, lw=1, alpha=0.94)
            elif hasattr(poly, "geoms"):
                for p in poly.geoms:
                    draw(p, ax)  # noqa: B023

        draw(polys[name])
        for v in passes:
            ax.scatter(v[:, 0], v[:, 1], s=31, facecolors="none", edgecolors=teal, lw=0.85)
        ax.scatter(xy[:, 0], xy[:, 1], s=14, facecolors=gold, edgecolors=bg, lw=0.36, zorder=4)
        ax.set(xlim=(x - dx, x + dx), ylim=(y - dy, y + dy), xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_color("#52657a")
        ax.plot([x - dx + 0.011, x - dx + 0.011 + 2 / 92.3], [y - dy + 0.008] * 2, lw=2, c=white)
        ax.text(x - dx + 0.011, y - dy + 0.011, "2 km", color=white, fontsize=9)
        ax.text(0.96, 0.93, "N ↑", transform=ax.transAxes, color=white, ha="right", weight="bold")
        label(left, 0.709, name, 18, white, True)
        count = int(within(*xy.T).sum())
        label(
            left,
            0.674,
            f"{count} candidates in view   /   {inside[name].sum()} inside perimeter",
            11,
            muted,
        )
    label(
        0.046,
        0.121,
        f"Outside the final polygons: {int((~covered).sum())} pixels. "
        f"Within 500 m of VIIRS among these: {int(((~covered) & (near <= 500)).sum())}.",
        12,
        white,
        True,
    )
    label(
        0.046,
        0.078,
        "OroraTech LWIR background. Final boundaries include later growth.",
        10,
        muted,
    )
    label(
        0.046,
        0.045,
        "FOREST F002-IR1   /   NASA FIRMS S-NPP and NOAA-20, Type 0   /   CAL FIRE FRAP 2025",
        10,
        muted,
    )
    fig.savefig(out / "comparison.png", dpi=180)
    fig.savefig(out / "comparison.pdf")
    plt.close(fig)
