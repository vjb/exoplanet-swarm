"""Light curves: load them, put each quarter on the same scale, flatten slow changes."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

LONG_CADENCE_DAYS = 29.4244 / 60 / 24
# A pause longer than this starts a new segment. Kepler paused about once a
# month to send data home, and rolled between quarters.
SEGMENT_GAP_DAYS = 0.75
SMOOTHING_READINGS = 49  # one day
# Days (Kepler time, BJD - 2454833) that fall in the pauses between quarters 1 to 8.
QUARTER_BREAKS = (167.0, 259.4, 350.7, 443.0, 538.6, 629.4, 720.0)
SAMPLE = Path(__file__).resolve().parent.parent / "data" / "kepler186_sample.csv"


@dataclass(frozen=True)
class LightCurve:
    time: np.ndarray  # days, increasing
    flux: np.ndarray
    quarter: np.ndarray  # quarter number of each reading

    def __post_init__(self) -> None:
        if not len(self.time) == len(self.flux) == len(self.quarter):
            raise ValueError("time, flux and quarter must have the same length")
        if len(self.time) == 0:
            raise ValueError("light curve is empty")
        if np.any(np.diff(self.time) < 0):
            raise ValueError("time must be increasing")

    def keep(self, mask: np.ndarray) -> LightCurve:
        return LightCurve(self.time[mask], self.flux[mask], self.quarter[mask])

    @property
    def baseline(self) -> float:
        return float(self.time[-1] - self.time[0])

    def segments(self) -> list[slice]:
        """Runs of readings with no quarter change and no pause over SEGMENT_GAP_DAYS."""
        cuts = np.flatnonzero(
            (np.diff(self.time) > SEGMENT_GAP_DAYS) | (np.diff(self.quarter) != 0)
        )
        edges = [0, *(cuts + 1), len(self.time)]
        return [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]


def load_sample(path: Path = SAMPLE) -> LightCurve:
    """The bundled Kepler-186 readings. The file has no quarter column, so use the dates."""
    with open(path, newline="") as f:
        rows = [(float(r["time"]), float(r["flux"])) for r in csv.DictReader(f)]
    time, flux = np.array(rows).T
    lc = LightCurve(time, flux, np.searchsorted(QUARTER_BREAKS, time) + 1)
    return lc.keep(~slow_copies(lc))


def slow_copies(lc: LightCurve) -> np.ndarray:
    """Marks 29.4 minute readings mixed in among fast readings of the same hours.

    Quarter 7 of the bundled file holds both versions, at different brightness levels.
    A slow reading sits between the fast ones, three quarters of a step from each side.
    """
    found = np.zeros(len(lc.time), dtype=bool)
    for q in np.unique(lc.quarter):
        rows = np.flatnonzero(lc.quarter == q)
        steps = np.diff(lc.time[rows])
        step = np.median(steps)
        if step < 0.5 * LONG_CADENCE_DAYS:
            off_beat = (steps > 0.6 * step) & (steps < 0.9 * step)
            found[rows[1:-1]] = off_beat[:-1] & off_beat[1:]
    return found


def to_long_cadence(lc: LightCurve) -> LightCurve:
    """Average faster readings into Kepler's usual 29.4 minutes, so all carry equal weight."""
    if np.median(np.diff(lc.time)) > 0.9 * LONG_CADENCE_DAYS:
        return lc
    bins = np.floor((lc.time - lc.time[0]) / LONG_CADENCE_DAYS).astype(int)
    # Never average across a quarter change.
    _, index = np.unique(np.stack([lc.quarter, bins]), axis=1, return_inverse=True)
    index = np.ravel(index)
    n = np.bincount(index)
    return LightCurve(
        np.bincount(index, lc.time) / n,
        np.bincount(index, lc.flux) / n,
        np.rint(np.bincount(index, lc.quarter) / n).astype(int),
    )


def normalise_quarters(lc: LightCurve) -> LightCurve:
    """Divide each quarter by its own median.

    A star lands on a different detector each quarter, so its raw level jumps.
    """
    flux = lc.flux.astype(float).copy()
    for q in np.unique(lc.quarter):
        rows = lc.quarter == q
        level = np.median(flux[rows])
        if not level > 0:
            raise ValueError(f"quarter {q} has no positive brightness level")
        flux[rows] /= level
    return LightCurve(lc.time, flux, lc.quarter)


def robust_scatter(values: np.ndarray) -> float:
    """Standard deviation estimated from the median, so dips and spikes barely move it."""
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def flatten(lc: LightCurve, window_days: float = 1.5, spike_sigma: float = 4.0) -> LightCurve:
    """Divide out slow changes in each segment, then drop upward spikes.

    Downward outliers are kept: in a planet search they are the signal.

    A running median ignores short dips, but it copies a steadily rising or falling
    star exactly and so hides its noise. Smoothing the median afterwards fixes that.
    """
    flux = lc.flux.copy()
    for part in lc.segments():
        size = max(3, int(round(window_days / LONG_CADENCE_DAYS)) | 1)
        trend = median_filter(flux[part], size=size, mode="nearest")
        if len(trend) >= SMOOTHING_READINGS:
            trend = savgol_filter(trend, SMOOTHING_READINGS, polyorder=2)
        flux[part] /= trend
    keep = flux < 1 + spike_sigma * robust_scatter(flux)
    return LightCurve(lc.time, flux, lc.quarter).keep(keep)


def prepare(lc: LightCurve) -> LightCurve:
    good = np.isfinite(lc.time) & np.isfinite(lc.flux)
    return flatten(normalise_quarters(to_long_cadence(lc.keep(good))))
