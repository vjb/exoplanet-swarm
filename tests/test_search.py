import numpy as np
import pytest

from exoplanet_swarm.lightcurve import LightCurve, load_sample, prepare, robust_scatter
from exoplanet_swarm.search import find_candidate, period_grid
from tests.signals import add_dips, quiet_star


@pytest.mark.parametrize("period", [1.7, 6.1, 27.3])
def test_finds_a_planted_period_across_quarters(period):
    lc = add_dips(quiet_star(), period=period, depth=1e-3, duration=0.15)
    level = np.array([1.0, 1.046, 0.98, 1.01])[lc.quarter - 1]
    c = find_candidate(prepare(LightCurve(lc.time, lc.flux * level, lc.quarter)))
    assert c.period == pytest.approx(period, rel=5e-4)
    assert c.depth == pytest.approx(1e-3, rel=0.15)
    assert c.snr > 20


@pytest.mark.parametrize("swing_days, noise", [(5, 1e-4), (20, 1e-5)])
def test_finds_a_planet_around_a_strongly_varying_star(swing_days, noise):
    # A spotted star that swings by 2%. In the slow, quiet case a plain running median
    # copies the star exactly, noise included, and the search used to give up.
    lc = add_dips(quiet_star(noise=noise), period=9.4, depth=3e-3, duration=0.15)
    swing = 1 + 0.02 * np.sin(2 * np.pi * lc.time / swing_days)
    prepared = prepare(LightCurve(lc.time, lc.flux * swing, lc.quarter))
    assert 0.8 * noise < robust_scatter(prepared.flux) < 3 * noise
    c = find_candidate(prepared)
    assert c.period == pytest.approx(9.4, rel=5e-4)
    assert c.depth == pytest.approx(3e-3, rel=0.2)


def test_noise_alone_stays_below_the_detection_limit():
    for seed in range(3):
        c = find_candidate(prepare(quiet_star(seed=seed)))
        assert c is None or c.snr < 7.1


def test_a_dip_seen_twice_is_not_a_repeating_signal():
    lc = add_dips(quiet_star(quarters=1), period=40, depth=0.01, first=20)
    c = find_candidate(prepare(lc))
    assert c is None or abs(c.period - 40) > 1


def test_period_grid_never_skips_more_than_half_a_dip():
    grid = period_grid(400, 1, 50)
    assert grid[0] == pytest.approx(1) and grid[-1] == pytest.approx(50)
    duration = 13 / 24 * (grid[:-1] / 365.25) ** (1 / 3)
    drift = np.diff(grid) * 400 / grid[:-1]
    assert np.all(drift <= 0.51 * duration)


def test_real_kepler186_sample_gives_a_published_period():
    # Real readings. Periods of planets b to f from the NASA Exoplanet Archive.
    published = np.array([3.8867907, 7.267302, 13.342996, 22.407704, 129.9441])
    c = find_candidate(prepare(load_sample()))
    assert np.min(np.abs(c.period / published - 1)) < 0.001
    assert c.snr > 7.1
