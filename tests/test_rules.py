"""Each rule is tested on a made-up signal where the right answer is known."""
import numpy as np
import pytest

from exoplanet_swarm.lightcurve import LightCurve, prepare
from exoplanet_swarm.rules import check_candidate, check_star, flags_for
from exoplanet_swarm.search import build_candidate
from tests.signals import GAP_DAYS, QUARTER_DAYS, add_dips, quiet_star

PERIOD, DURATION, FIRST = 7.3, 0.2, 1.3


def check(lc, period=PERIOD, duration=DURATION, mid_time=FIRST):
    lc = prepare(lc)
    return check_candidate(lc, build_candidate(lc, period, mid_time, duration))


def planet(depth=2e-3, **kw):
    return add_dips(quiet_star(), PERIOD, depth, DURATION, FIRST, **kw)


@pytest.mark.parametrize("depth", [3e-4, 2e-3, 1e-2])
def test_a_clean_planet_passes_every_rule(depth):
    result = check(planet(depth))
    assert (result.verdict, result.flags) == ("planet", [])
    assert all(m["testable"] for m in result.measurements.values())


def test_a_clean_planet_passes_from_search_to_verdict():
    result = check_star(prepare(planet()))
    assert result.verdict == "planet"
    assert result.candidate["period"] == pytest.approx(PERIOD, rel=5e-4)


def test_unequal_alternate_dips_are_flagged():
    lc = add_dips(quiet_star(), PERIOD, 2.0e-3, DURATION, FIRST, every=2, skip=0)
    lc = add_dips(lc, PERIOD, 1.4e-3, DURATION, FIRST, every=2, skip=1)
    result = check(lc)
    assert result.flags == ["odd_even"]
    assert result.measurements["odd_even"]["difference_fraction"] == pytest.approx(0.3, abs=0.05)


@pytest.mark.parametrize("sigma, fraction, flagged", [
    (9, 0.30, True), (9, 0.05, False), (2, 0.30, False), (4, 0.10, True),
])
def test_odd_even_needs_a_clear_and_worthwhile_difference(sigma, fraction, flagged):
    m = {"testable": True, "difference_sigma": sigma, "difference_fraction": fraction}
    assert flags_for({"odd_even": m}) == (["odd_even"] if flagged else [])


@pytest.mark.parametrize("phase", [0.5, 0.37])
def test_a_second_dip_is_flagged_and_located(phase):
    lc = add_dips(planet(5e-3), PERIOD, 1e-3, DURATION, FIRST + phase * PERIOD)
    result = check(lc)
    assert result.flags == ["secondary_eclipse"]
    m = result.measurements["secondary_eclipse"]
    assert m["phase"] == pytest.approx(phase, abs=0.01)
    assert m["fraction_of_main_depth"] == pytest.approx(0.2, abs=0.04)


def test_a_tiny_second_dip_is_not_flagged():
    # A hot planet can vanish behind its star with a very shallow dip.
    lc = add_dips(planet(1e-2), PERIOD, 2e-4, DURATION, FIRST + PERIOD / 2)
    assert "secondary_eclipse" not in check(lc).flags


def test_a_v_shape_is_flagged():
    result = check(planet(5e-3, ingress=0.5), duration=0.13)
    assert result.flags == ["shape"]


def test_a_short_dip_cannot_be_tested_for_shape():
    lc = add_dips(quiet_star(), PERIOD, 5e-3, 0.05, FIRST, ingress=0.5)
    result = check(lc, duration=0.05)
    assert result.measurements["shape"]["testable"] is False
    assert "shape" not in result.flags


def test_a_dip_beside_every_quarter_break_is_flagged():
    # The brightness sags just after each break: period equals the quarter length.
    result = check(
        add_dips(quiet_star(quarters=5), QUARTER_DAYS, 2e-3, DURATION, 0.5),
        period=QUARTER_DAYS, mid_time=0.5,
    )
    assert "quarter_seams" in result.flags
    assert result.measurements["quarter_seams"]["signal_share_near_breaks"] == pytest.approx(1)


def test_a_third_of_the_quarter_period_is_flagged_when_breaks_carry_the_signal():
    lc = add_dips(quiet_star(quarters=5), QUARTER_DAYS, 2e-3, DURATION, 0.5)
    result = check(lc, period=QUARTER_DAYS / 3, mid_time=0.5)
    assert "quarter_seams" in result.flags


def test_the_same_period_away_from_breaks_is_not_flagged():
    first = (QUARTER_DAYS - GAP_DAYS) / 2
    lc = add_dips(quiet_star(quarters=5), QUARTER_DAYS, 2e-3, DURATION, first)
    assert "quarter_seams" not in check(lc, period=QUARTER_DAYS, mid_time=first).flags


def test_noise_is_a_weak_signal():
    assert "weak_signal" in check(quiet_star()).flags


def test_no_signal_is_a_false_alarm():
    lc = quiet_star(quarters=1)
    flat = LightCurve(lc.time, np.ones(len(lc.time)), lc.quarter)
    result = check_star(flat)
    assert (result.verdict, result.flags) == ("false_alarm", ["no_signal"])
