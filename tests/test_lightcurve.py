import numpy as np
import pytest

from exoplanet_swarm.lightcurve import (
    LONG_CADENCE_DAYS,
    SAMPLE,
    LightCurve,
    flatten,
    load_sample,
    normalise_quarters,
    prepare,
    to_long_cadence,
)
from tests.signals import add_dips, quiet_star


def test_each_quarter_is_normalised_on_its_own():
    lc = quiet_star(quarters=3)
    jumps = np.array([1.0, 1.046, 0.93])[lc.quarter - 1]
    fixed = normalise_quarters(LightCurve(lc.time, lc.flux * jumps, lc.quarter))
    for q in (1, 2, 3):
        assert np.median(fixed.flux[fixed.quarter == q]) == pytest.approx(1, abs=1e-9)


def test_deep_dips_survive_cleaning():
    # Clipping both ways at three standard deviations would delete these dips.
    lc = add_dips(quiet_star(), period=8, depth=0.02)
    old_style_clip = np.abs(lc.flux - np.median(lc.flux)) <= 3 * np.std(lc.flux)
    assert lc.flux[old_style_clip].min() > 0.985
    assert prepare(lc).flux.min() < 0.982


def test_slow_changes_and_upward_spikes_are_removed():
    lc = quiet_star()
    flux = lc.flux * (1 + 0.01 * np.sin(lc.time / 4))
    flux[100] = 1.5
    out = flatten(LightCurve(lc.time, flux, lc.quarter))
    assert np.std(out.flux) < 2e-4
    assert out.flux.max() < 1.01


def test_fast_readings_are_averaged_without_mixing_quarters():
    time = np.arange(0, 2, LONG_CADENCE_DAYS / 30)
    quarter = np.where(time < 1, 1, 2)
    out = to_long_cadence(LightCurve(time, quarter.astype(float), quarter))
    assert np.median(np.diff(out.time)) == pytest.approx(LONG_CADENCE_DAYS, rel=0.05)
    assert set(out.flux) == {1.0, 2.0}


def test_bundled_sample_has_mismatched_quarters_until_normalised():
    raw = load_sample()
    levels = [np.median(raw.flux[raw.quarter == q]) for q in np.unique(raw.quarter)]
    assert max(levels) - min(levels) > 0.04
    fixed = normalise_quarters(raw)
    levels = [np.median(fixed.flux[fixed.quarter == q]) for q in np.unique(fixed.quarter)]
    assert max(levels) - min(levels) < 1e-9


def test_second_copy_of_quarter_7_is_dropped_from_the_sample():
    with open(SAMPLE) as f:
        in_file = sum(1 for _ in f) - 1
    raw = load_sample()
    assert in_file == 73_023
    assert in_file - len(raw.time) == 2_113
    # The copy sat about 1% above the fast readings in the first month of quarter 7.
    month = raw.flux[(raw.time > 631) & (raw.time < 660)]
    assert np.mean(month > 0.9965) < 0.01


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        LightCurve(np.array([2.0, 1.0]), np.ones(2), np.ones(2, int))
    with pytest.raises(ValueError):
        LightCurve(np.array([]), np.array([]), np.array([], int))
