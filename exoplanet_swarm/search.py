"""Search a prepared light curve for the strongest repeating dip."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from astropy.timeseries import BoxLeastSquares

from .lightcurve import LONG_CADENCE_DAYS, LightCurve, robust_scatter

MIN_PERIOD_DAYS = 0.7
MAX_PERIOD_DAYS = 50.0
MIN_EVENTS = 3


@dataclass(frozen=True)
class Candidate:
    period: float  # days
    mid_time: float  # middle of one dip, days
    duration: float  # days
    depth: float  # fraction of the star's light
    snr: float  # depth divided by its uncertainty
    events: int  # dips with data

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Events:
    """One row per expected dip that has data."""

    number: np.ndarray  # count of periods from mid_time
    time: np.ndarray
    depth: np.ndarray
    error: np.ndarray


def expected_duration(period: np.ndarray | float) -> np.ndarray | float:
    """Longest transit of a Sun-like star: 13 hours at one year, shorter closer in."""
    return 13 / 24 * (np.asarray(period) / 365.25) ** (1 / 3)


def period_grid(baseline: float, low: float, high: float) -> np.ndarray:
    """Trial periods close enough that a dip never drifts by over half its length."""
    # Solves dP/di = 0.5 * duration(P) * P / baseline exactly.
    rate = 0.5 * 13 / 24 / 365.25 ** (1 / 3) / baseline / 3
    a, b = low ** (-1 / 3), high ** (-1 / 3)
    return np.linspace(a, b, max(2, int(np.ceil((a - b) / rate)) + 1)) ** -3


def measure_events(lc: LightCurve, period: float, mid_time: float, duration: float) -> Events:
    """Depth of each dip against the readings just before and after it."""
    number = np.rint((lc.time - mid_time) / period).astype(int)
    offset = np.abs(lc.time - mid_time - number * period)
    inside = offset < duration / 2
    around = (offset > 0.75 * duration) & (offset < 2 * duration + LONG_CADENCE_DAYS)
    first = number.min()
    size = number.max() - first + 1

    def total(mask: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        values = None if weights is None else weights[mask]
        return np.bincount(number[mask] - first, values, minlength=size)

    n_in, n_out = total(inside), total(around)
    # At least half the expected readings in the dip, and some on each count outside.
    ok = (n_in >= max(1.0, 0.5 * duration / LONG_CADENCE_DAYS)) & (n_out >= 2)
    depth = total(around, lc.flux)[ok] / n_out[ok] - total(inside, lc.flux)[ok] / n_in[ok]
    error = robust_scatter(lc.flux) * np.sqrt(1 / n_in[ok] + 1 / n_out[ok])
    numbers = np.flatnonzero(ok) + first
    return Events(numbers, mid_time + numbers * period, depth, error)


def weighted_depth(events: Events) -> tuple[float, float]:
    """Mean depth and its error. If dips scatter more than noise allows, the error grows."""
    if len(events.depth) == 0:
        return 0.0, float("inf")
    w = 1 / events.error**2
    mean = float(np.sum(w * events.depth) / np.sum(w))
    error = float(np.sum(w) ** -0.5)
    if len(events.depth) > 1:
        chi2 = float(np.sum(w * (events.depth - mean) ** 2)) / (len(events.depth) - 1)
        error *= max(1.0, chi2**0.5)
    return mean, error


def build_candidate(lc: LightCurve, period: float, mid_time: float, duration: float) -> Candidate:
    events = measure_events(lc, period, mid_time, duration)
    depth, error = weighted_depth(events)
    return Candidate(period, mid_time, duration, depth, depth / error, len(events.depth))


def _best(model: BoxLeastSquares, periods: np.ndarray, durations: np.ndarray) -> tuple:
    result = model.power(periods, durations, oversample=5)
    i = int(np.argmax(result.power))
    return (
        float(result.power[i]), float(result.period[i]),
        float(result.transit_time[i]), float(result.duration[i]),
    )


def find_candidate(
    lc: LightCurve, low: float = MIN_PERIOD_DAYS, high: float = MAX_PERIOD_DAYS
) -> Candidate | None:
    """Strongest repeating dip seen at least MIN_EVENTS times, or None."""
    high = min(high, lc.baseline / MIN_EVENTS)
    scatter = robust_scatter(lc.flux)
    if high <= low or scatter == 0:
        return None
    model = BoxLeastSquares(lc.time, lc.flux, dy=np.full(len(lc.time), scatter))
    # Search in period bands, each with dip lengths that make sense for it.
    bands = np.geomspace(low, high, max(2, int(np.ceil(np.log2(high / low))) + 1))
    peaks = []
    for a, b in zip(bands[:-1], bands[1:]):
        durations = np.unique(np.clip(
            expected_duration((a * b) ** 0.5) * np.array([0.35, 0.6, 1.0, 1.6]),
            2 * LONG_CADENCE_DAYS, 0.25 * a,
        ))
        grid = period_grid(lc.baseline, a, b)
        peaks.append((*_best(model, grid, durations), durations))
    for _, period, _, _, durations in sorted(peaks, key=lambda p: -p[0]):
        # Second, finer pass around the peak.
        step = expected_duration(period) * period / lc.baseline
        fine = np.linspace(period - step, period + step, 201)
        lengths = np.unique(np.clip(
            np.geomspace(durations.min(), durations.max() * 1.3, 10),
            2 * LONG_CADENCE_DAYS, 0.25 * period,
        ))
        _, period, mid_time, duration = _best(model, fine, lengths)
        candidate = build_candidate(lc, period, mid_time, duration)
        if candidate.events >= MIN_EVENTS and candidate.depth > 0:
            return candidate
    return None
