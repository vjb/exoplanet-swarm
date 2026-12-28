"""Made-up light curves with known answers. Nothing here is real star data."""
import numpy as np

from exoplanet_swarm.lightcurve import LONG_CADENCE_DAYS, LightCurve

QUARTER_DAYS = 90.0
GAP_DAYS = 2.0


def quiet_star(quarters=4, noise=1e-4, seed=0) -> LightCurve:
    rng = np.random.default_rng(seed)
    time, quarter = [], []
    for q in range(quarters):
        t = np.arange(q * QUARTER_DAYS, (q + 1) * QUARTER_DAYS - GAP_DAYS, LONG_CADENCE_DAYS)
        time.append(t)
        quarter.append(np.full(len(t), q + 1))
    time = np.concatenate(time)
    return LightCurve(time, 1 + rng.normal(0, noise, len(time)), np.concatenate(quarter))


def add_dips(lc, period, depth, duration=0.2, first=1.3, ingress=0.1, every=1, skip=0):
    """Trapezoid dips. ingress=0.5 is a V. every/skip pick alternate dips."""
    number = np.rint((lc.time - first) / period)
    x = np.abs(lc.time - first - number * period)
    dip = np.clip((duration / 2 - x) / (ingress * duration), 0, 1)
    dip[number % every != skip] = 0
    return LightCurve(lc.time, lc.flux * (1 - depth * dip), lc.quarter)
