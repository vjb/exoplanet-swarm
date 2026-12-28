"""Follow-up measurements on a candidate dip. Each returns plain numbers, no verdict.

`testable` is False when the data cannot answer the question; the other numbers
are then left out.
"""
from __future__ import annotations

import numpy as np

from .lightcurve import LONG_CADENCE_DAYS, LightCurve, robust_scatter
from .search import Candidate, expected_duration, measure_events, weighted_depth

SEAM_WINDOW_DAYS = 1.0
MIN_SHAPE_DURATION_DAYS = 3 * LONG_CADENCE_DAYS
FLAT_INGRESS = (0.05, 0.1, 0.15, 0.2, 0.25)
V_INGRESS = (0.45, 0.5)
OTHER_INGRESS = (0.3, 0.35, 0.4)


def _events(lc: LightCurve, c: Candidate):
    return measure_events(lc, c.period, c.mid_time, c.duration)


def odd_even(lc: LightCurve, c: Candidate) -> dict:
    """Do alternate dips differ in depth?

    Two stars eclipsing each other give two unequal dips per orbit, which a
    search can mistake for one dip at half the period.
    """
    e = _events(lc, c)
    odd = e.number % 2 == 1
    if odd.sum() < 2 or (~odd).sum() < 2:
        return {"testable": False, "reason": "fewer than two odd or two even dips"}
    groups = []
    for rows in (odd, ~odd):
        groups.append(weighted_depth(type(e)(e.number[rows], e.time[rows],
                                             e.depth[rows], e.error[rows])))
    (a, da), (b, db) = groups
    return {
        "testable": True,
        "odd_depth_ppm": a * 1e6,
        "even_depth_ppm": b * 1e6,
        "difference_sigma": abs(a - b) / float(np.hypot(da, db)),
        "difference_fraction": abs(a - b) / max(abs(a), abs(b)),
    }


def secondary_eclipse(lc: LightCurve, c: Candidate) -> dict:
    """Is there a second, weaker dip elsewhere in the orbit?

    A planet is too dim for its own disappearance to matter much; a star is not.
    """
    phase = ((lc.time - c.mid_time) / c.period) % 1.0
    width = c.duration / c.period
    if width > 0.15:
        return {"testable": False, "reason": "the dip fills too much of the orbit"}
    rest = (phase > 1.5 * width) & (phase < 1 - 1.5 * width)
    level = float(np.median(lc.flux[rest]))
    scatter = robust_scatter(lc.flux)
    centres = np.arange(2 * width, 1 - 2 * width, width / 4)
    order = np.argsort(phase)
    sorted_phase, sums = phase[order], np.r_[0.0, np.cumsum(level - lc.flux[order])]
    lo = np.searchsorted(sorted_phase, centres - width / 2)
    hi = np.searchsorted(sorted_phase, centres + width / 2)
    n = hi - lo
    enough = n >= max(3, 0.5 * np.median(n))
    if enough.sum() < 10:
        return {"testable": False, "reason": "too few readings away from the main dip"}
    depth = (sums[hi] - sums[lo])[enough] / n[enough]
    # Leftover wobble in the star counts as noise too.
    noise = np.maximum(scatter / np.sqrt(n[enough]), robust_scatter(depth))
    i = int(np.argmax(depth / noise))
    return {
        "testable": True,
        "phase": float(centres[enough][i]),
        "depth_ppm": float(depth[i]) * 1e6,
        "sigma": float(depth[i] / noise[i]),
        "fraction_of_main_depth": float(depth[i]) / c.depth,
    }


def _trapezoid(offset: np.ndarray, total: float, ingress: float) -> np.ndarray:
    """Unit-depth dip averaged over one 29.4 minute reading. ingress=0.5 is a pure V."""
    shifts = (np.arange(7) - 3) / 7 * LONG_CADENCE_DAYS
    x = np.abs(offset[:, None] + shifts)
    return np.clip((total / 2 - x) / (ingress * total), 0, 1).mean(axis=1)


def shape(lc: LightCurve, c: Candidate) -> dict:
    """Is the dip flat-bottomed (small body crossing) or V-shaped (grazing eclipse)?"""
    if c.duration < MIN_SHAPE_DURATION_DAYS:
        return {"testable": False, "reason": "dip shorter than three readings"}
    offset = (lc.time - c.mid_time + c.period / 2) % c.period - c.period / 2
    near = np.abs(offset) < min(2 * c.duration, c.period / 2)
    # Group into short time bins to keep the fit quick.
    width = max(c.duration / 30, 1e-4)
    bins = np.floor(offset[near] / width).astype(int)
    _, index, n = np.unique(bins, return_inverse=True, return_counts=True)
    index = np.ravel(index)
    x = np.bincount(index, offset[near]) / n
    y = np.bincount(index, lc.flux[near]) / n
    w = n / robust_scatter(lc.flux) ** 2

    def misfit(ingress: float) -> tuple[float, float]:
        best = (np.inf, 0.0)
        for total in c.duration * np.linspace(0.8, 2.2, 15):
            for shift in c.duration * np.linspace(-0.1, 0.1, 5):
                m = _trapezoid(x - shift, total, ingress)
                mm, ym = np.average(m, weights=w), np.average(y, weights=w)
                var = np.sum(w * (m - mm) ** 2)
                if var <= 0:
                    continue
                slope = np.sum(w * (m - mm) * (y - ym)) / var
                chi2 = float(np.sum(w * (y - ym - slope * (m - mm)) ** 2))
                if chi2 < best[0]:
                    best = (chi2, float(-slope))
        return best

    fits = {i: misfit(i) for i in (*FLAT_INGRESS, *OTHER_INGRESS, *V_INGRESS)}
    best = min(fits, key=lambda i: fits[i][0])
    return {
        "testable": True,
        "ingress_fraction": best,
        "v_better_than_flat_by": min(fits[i][0] for i in FLAT_INGRESS)
        - min(fits[i][0] for i in V_INGRESS),
        "fitted_depth_ppm": fits[best][1] * 1e6,
        "duration_vs_sun_like_star": c.duration / float(expected_duration(c.period)),
    }


def quarter_seams(lc: LightCurve, c: Candidate) -> dict:
    """Does the signal come mostly from dips beside breaks in the data?

    The telescope warmed and cooled around each break, which can fake a dip.
    """
    e = _events(lc, c)
    signal = e.depth / e.error**2
    if len(e.depth) < 3 or signal.sum() <= 0:
        return {"testable": False, "reason": "fewer than three dips with data"}
    parts = lc.segments()
    edges = np.array([lc.time[i] for p in parts for i in (p.start, p.stop - 1)])
    near = np.min(np.abs(e.time[:, None] - edges), axis=1) < SEAM_WINDOW_DAYS + c.duration / 2
    far = type(e)(e.number[~near], e.time[~near], e.depth[~near], e.error[~near])
    depth, error = weighted_depth(far)
    return {
        "testable": True,
        "dips": len(e.depth),
        "dips_near_breaks": int(near.sum()),
        "signal_share_near_breaks": float(signal[near].sum() / signal.sum()),
        "snr_without_them": depth / error,
    }


def depth_by_quarter(lc: LightCurve, c: Candidate) -> dict:
    """Depth in each quarter. Light from a neighbouring star leaks in by different
    amounts each quarter, so a dip on the neighbour tends to change depth."""
    e = _events(lc, c)
    if len(e.depth) == 0:
        return {"testable": False, "reason": "no dips with data"}
    where = np.clip(np.searchsorted(lc.time, e.time), 0, len(lc.time) - 1)
    quarter = lc.quarter[where]
    rows = []
    for q in np.unique(quarter):
        m = quarter == q
        d, err = weighted_depth(type(e)(e.number[m], e.time[m], e.depth[m], e.error[m]))
        rows.append({"quarter": int(q), "dips": int(m.sum()),
                     "depth_ppm": d * 1e6, "error_ppm": err * 1e6})
    if len(rows) < 2:
        return {"testable": False, "reason": "dips in fewer than two quarters"}
    d = np.array([r["depth_ppm"] for r in rows])
    w = np.array([r["error_ppm"] for r in rows]) ** -2.0
    chi2 = float(np.sum(w * (d - np.average(d, weights=w)) ** 2))
    return {"testable": True, "quarters": rows, "variation_chi2_per_dof": chi2 / (len(rows) - 1)}
