"""The measurements an agent may ask for, and the shared log of what came back."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import checks
from .lightcurve import LightCurve
from .rules import DEFAULT, flags_for
from .search import Candidate, build_candidate

PERIOD_FACTORS = (0.5, 1, 2)
DESCRIPTIONS = {
    "odd_even": (
        "Compare the depth of odd and even dips. Two eclipsing stars can look like one "
        "dip at half the true period; their alternate dips then differ."
    ),
    "secondary_eclipse": (
        "Look for the strongest second dip elsewhere in the orbit. A companion star "
        "usually gives one; a planet gives none or a very shallow one."
    ),
    "shape": (
        "Fit flat-bottomed and V-shaped dips. ingress_fraction 0.5 is a pure V, typical "
        "of a grazing eclipse by a star. Also compares dip length with a Sun-like star."
    ),
    "quarter_seams": (
        "Measure how much of the signal comes from dips within a day of a break in the "
        "data, where the telescope's temperature changed."
    ),
    "depth_by_quarter": (
        "Depth in each quarter. A dip on a neighbouring star leaks in by different "
        "amounts each quarter. variation_chi2_per_dof near 1 means steady."
    ),
}


def tool_specs() -> list[dict]:
    schema = {
        "type": "object",
        "properties": {
            "period_factor": {
                "type": "number",
                "enum": list(PERIOD_FACTORS),
                "description": "Test at this multiple of the candidate period. Usually 1.",
            }
        },
        "required": ["period_factor"],
        "additionalProperties": False,
    }
    return [{"name": n, "description": d, "input_schema": schema} for n, d in DESCRIPTIONS.items()]


def rounded(value):
    """Three significant figures: enough to argue from, too few to look a star up by."""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(f"{value:.3g}") if isinstance(value, float) else value


@dataclass
class Evidence:
    """Numbered results. Both sides write here; the judge reads only this and the arguments."""

    lc: LightCurve
    candidate: Candidate
    entries: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        c = self.candidate
        self._add("search", {}, "search", {
            "period_days": c.period, "depth_ppm": c.depth * 1e6,
            "dip_hours": c.duration * 24, "signal_to_noise": c.snr, "dips_seen": c.events,
        })

    def _add(self, tool: str, args: dict, side: str, result: dict) -> dict:
        entry = {"id": f"E{len(self.entries) + 1}", "tool": tool, "args": args,
                 "asked_by": [side], "result": rounded(result)}
        self.entries.append(entry)
        return entry

    def measure(self, tool: str, args: dict, side: str) -> dict:
        if tool not in DESCRIPTIONS:
            raise ValueError(f"no tool called {tool!r}")
        if set(args) != {"period_factor"} or args["period_factor"] not in PERIOD_FACTORS:
            raise ValueError(f"period_factor must be one of {PERIOD_FACTORS}")
        for entry in self.entries:
            if entry["tool"] == tool and entry["args"] == args:
                if side not in entry["asked_by"]:
                    entry["asked_by"].append(side)
                return entry
        c = self.candidate
        c = build_candidate(self.lc, c.period * args["period_factor"], c.mid_time, c.duration)
        result = dict(getattr(checks, tool)(self.lc, c))
        if tool != "depth_by_quarter":
            result["over_rule_threshold"] = bool(flags_for({tool: result}, DEFAULT))
        return self._add(tool, args, side, result)

    def ids(self) -> set[str]:
        return {e["id"] for e in self.entries}

    def as_text(self) -> str:
        return "\n".join(
            json.dumps({k: e[k] for k in ("id", "tool", "args", "result")}) for e in self.entries
        )
