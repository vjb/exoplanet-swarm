"""The rule check: every test on every candidate, fixed thresholds, no model calls."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from . import checks
from .lightcurve import LightCurve
from .search import Candidate, find_candidate

PLANET, FALSE_ALARM = "planet", "false_alarm"


@dataclass(frozen=True)
class Thresholds:
    # Weakest signal worth calling a detection. 7.1 is the Kepler mission's own limit.
    min_snr: float = 7.1
    # Odd and even dips must differ clearly and by a worthwhile amount.
    odd_even_sigma: float = 4.0
    odd_even_fraction: float = 0.10
    # A second dip must be real and not tiny next to the main one.
    secondary_sigma: float = 5.0
    secondary_fraction: float = 0.05
    # A V must fit better than any flat-bottomed dip by this much chi-squared (three sigma).
    v_shape_chi2: float = 9.0
    # Half or more of the signal beside breaks in the data.
    seam_share: float = 0.5


DEFAULT = Thresholds()


@dataclass(frozen=True)
class RuleResult:
    verdict: str
    flags: list[str]
    candidate: dict | None
    measurements: dict

    def as_dict(self) -> dict:
        return asdict(self)


def flags_for(measurements: dict, t: Thresholds = DEFAULT) -> list[str]:
    m = {k: v for k, v in measurements.items() if v["testable"]}
    flags = []
    if (r := m.get("odd_even")) and (
        r["difference_sigma"] >= t.odd_even_sigma
        and r["difference_fraction"] >= t.odd_even_fraction
    ):
        flags.append("odd_even")
    if (r := m.get("secondary_eclipse")) and (
        r["sigma"] >= t.secondary_sigma and r["fraction_of_main_depth"] >= t.secondary_fraction
    ):
        flags.append("secondary_eclipse")
    if (r := m.get("shape")) and r["v_better_than_flat_by"] >= t.v_shape_chi2:
        flags.append("shape")
    if (r := m.get("quarter_seams")) and r["signal_share_near_breaks"] >= t.seam_share:
        flags.append("quarter_seams")
    return flags


def check_candidate(lc: LightCurve, c: Candidate | None, t: Thresholds = DEFAULT) -> RuleResult:
    if c is None:
        return RuleResult(FALSE_ALARM, ["no_signal"], None, {})
    measurements = {
        "odd_even": checks.odd_even(lc, c),
        "secondary_eclipse": checks.secondary_eclipse(lc, c),
        "shape": checks.shape(lc, c),
        "quarter_seams": checks.quarter_seams(lc, c),
    }
    flags = flags_for(measurements, t)
    if c.snr < t.min_snr:
        flags.insert(0, "weak_signal")
    return RuleResult(FALSE_ALARM if flags else PLANET, flags, c.as_dict(), measurements)


def check_star(lc: LightCurve, t: Thresholds = DEFAULT) -> RuleResult:
    """Search a prepared light curve, then run every rule on what was found."""
    return check_candidate(lc, find_candidate(lc), t)
