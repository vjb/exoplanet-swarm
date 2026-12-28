"""One picture per star: raw readings, prepared readings, and the folded dip."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .lightcurve import LightCurve
from .search import Candidate


def draw(raw: LightCurve, prepared: LightCurve, c: Candidate, title: str, path: Path) -> None:
    fig = Figure(figsize=(11, 8), constrained_layout=True)
    grid = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.4])
    fig.suptitle(title)

    top = fig.add_subplot(grid[0])
    middle = fig.add_subplot(grid[1], sharex=top)
    for q in np.unique(raw.quarter):
        rows = raw.quarter == q
        step = max(1, rows.sum() // 5000)
        top.plot(raw.time[rows][::step], raw.flux[rows][::step], ".", ms=1.5, label=f"Q{q}")
    top.set_title("As downloaded, one colour per quarter", loc="left", fontsize=10)
    top.set_ylabel("Brightness")
    top.legend(ncol=8, markerscale=6, fontsize=8, frameon=False)

    middle.plot(prepared.time, prepared.flux, ".", ms=1.5, color="0.45")
    middle.set_title("Quarters matched, slow changes removed", loc="left", fontsize=10)
    middle.set_ylabel("Brightness")
    middle.set_xlabel("Days (BJD - 2454833)")

    bottom = fig.add_subplot(grid[2])
    hours, flux, bin_hours, binned = fold(prepared, c)
    bottom.plot(hours, (flux - 1) * 1e6, ".", ms=2, color="0.8", label="Readings")
    bottom.plot(bin_hours, (binned - 1) * 1e6, "o", ms=4, color="C0", label="Average")
    half = c.duration * 12
    bottom.axvspan(-half, half, color="C1", alpha=0.15, lw=0, label="Dip found by the search")
    span = max(4 * c.depth * 1e6, 4 * np.std(flux) * 1e6)
    bottom.set_ylim(-span, span * 0.8)
    bottom.set_title(f"All dips stacked at {c.period:.4f} days", loc="left", fontsize=10)
    bottom.set_xlabel("Hours from the middle of the dip")
    bottom.set_ylabel("Change (ppm)")
    bottom.legend(fontsize=8, frameon=False, loc="upper right")
    fig.savefig(path, dpi=130)


def fold(lc: LightCurve, c: Candidate, bins: int = 60) -> tuple[np.ndarray, ...]:
    """Readings within three dip lengths of a dip, and their binned average."""
    offset = (lc.time - c.mid_time + c.period / 2) % c.period - c.period / 2
    reach = min(3 * c.duration, c.period / 2)
    near = np.abs(offset) < reach
    edges = np.linspace(-reach, reach, bins + 1)
    n, _ = np.histogram(offset[near], edges)
    total, _ = np.histogram(offset[near], edges, weights=lc.flux[near])
    full = n > 0
    centres = (edges[:-1] + edges[1:]) / 2
    return offset[near] * 24, lc.flux[near], centres[full] * 24, total[full] / n[full]
