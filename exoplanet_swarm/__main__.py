"""python -m exoplanet_swarm : search the bundled Kepler-186 readings."""
from __future__ import annotations

from pathlib import Path

from .charts import draw
from .lightcurve import load_sample, prepare
from .rules import check_candidate
from .search import find_candidate


def main() -> None:
    raw = load_sample()
    lc = prepare(raw)
    print(f"Kepler-186: {len(raw.time):,} readings used over {raw.baseline:.0f} days")
    candidate = find_candidate(lc)
    result = check_candidate(lc, candidate)
    if candidate is None:
        print("No repeating dip found")
        return
    print(f"Strongest repeating dip: every {candidate.period:.4f} days, "
          f"{candidate.depth * 1e6:.0f} ppm deep, {candidate.events} dips seen, "
          f"signal-to-noise {candidate.snr:.1f}")
    for name, m in result.measurements.items():
        state = "FLAG" if name in result.flags else "ok" if m["testable"] else "not testable"
        print(f"  {name:<18} {state}")
    print("Rule check says:", result.verdict.replace("_", " "))
    out = Path("kepler186.png")
    draw(raw, lc, candidate, "Kepler-186", out)
    print("Chart saved to", out)


if __name__ == "__main__":
    main()
