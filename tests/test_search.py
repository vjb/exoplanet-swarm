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


def planet_around_varying_star(swing, days, noise):
    lc = add_dips(quiet_star(noise=noise), period=9.4, depth=3e-3, duration=0.15)
    level = 1 + swing * np.sin(2 * np.pi * lc.time / days)
    return prepare(LightCurve(lc.time, lc.flux * level, lc.quarter))


@pytest.mark.parametrize("swing, days, noise", [(0.01, 5, 1e-4), (0.02, 20, 1e-5)])
def test_finds_a_planet_around_a_varying_star(swing, days, noise):
    # In the slow, quiet case a plain running median copies the star exactly, noise
    # included. The noise then measured as zero and the search gave up.
    lc = planet_around_varying_star(swing, days, noise)
    assert 0.8 * noise < robust_scatter(lc.flux) < 3 * noise
    c = find_candidate(lc)
    assert c.period == pytest.approx(9.4, rel=5e-4)
    assert c.depth == pytest.approx(3e-3, rel=0.2)


@pytest.mark.xfail(strict=True, reason="known limit: the star's own 5 day rhythm wins")
def test_known_limit_a_planet_hidden_by_a_fast_varying_star():
    c = find_candidate(planet_around_varying_star(0.02, 5, 1e-4))
    assert c.period == pytest.approx(9.4, rel=5e-4)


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
