---
name: test-vetting-rule
description: Add or test a Kepler transit-vetting measurement and rule threshold on synthetic signals and the tuning split without touching or invalidating the frozen held-out stars.
---

# Test a Vetting Rule Without Touching Held-Out Stars

Work from the repository root. `benchmark/frozen_rules.json` locks the SHA-256 hashes of `stars.csv`, `Thresholds`, and `lightcurve.py`, `search.py`, `checks.py`, and `rules.py`, and `results/rules_heldout.json` already records the one-shot held-out run.

## 1. Never run or inspect `heldout` while developing a rule

- `python -m benchmark.run_rules heldout` is a one-shot evaluation (`run_rules.py` stops with `SystemExit` if `results/rules_heldout.json` exists or if any hashed rule file differs from `HEAD:benchmark/frozen_rules.json`).
- Never read `results/rules_heldout.json`, pass star IDs (`kepid`), or use NASA Exoplanet Archive vetting flags inside `exoplanet_swarm/`.

## 2. Keep measurements separate from verdicts

1. **Measurement (`exoplanet_swarm/checks.py`):** add a pure function `(lc: LightCurve, c: Candidate) -> dict` returning `{"testable": False, "reason": "..."}` when data coverage is insufficient, and plain physical quantities (depths in ppm, `sigma`, chi-squared differences) when `"testable": True`. If debate agents should also access it, expose it in `exoplanet_swarm/tools.py`.
2. **Threshold & flag (`exoplanet_swarm/rules.py`):** add the threshold constant to `Thresholds` (`DEFAULT`), wire the flag into `flags_for(measurements, t)`, and attach the measurement in `check_candidate`.

## 3. Pitfalls from `LESSONS.md`

- **Do not clip downward dips (`LESSONS.md` #1):** outlier removal in `flatten` (`lightcurve.py`) must drop upward spikes only, never deep transits (`> 3 sigma` below baseline).
- **Guard against zero-scatter smooth stars & detrending windows (`LESSONS.md` #3):** `prepare()` detrends with a running median and `find_candidate()` searches near `expected_duration(period)`, so test rule thresholds directly via `check_candidate(lc, Candidate(...))` as well as end-to-end via `check_star(prepare(lc))`, and test low-noise curves so `robust_scatter` cannot divide by zero.
- **No uncalibrated probabilities (`LESSONS.md` #4):** report measurements and triggered rule flags only, never ad-hoc formulas like `1 - exp(-snr/10)`.

## 4. Prove on synthetic signals first, then check `tuning` only

1. Build a synthetic light curve in `tests/` using `quiet_star` and `add_dips` from `tests/signals.py` with a known ground-truth verdict that **fails** before your rule change and passes after.
2. Run offline checks (zero network or model calls):
   ```sh
   ruff check .
   pytest -q
   ```
3. If Kepler cache files are present locally, evaluate strictly on the tuning split:
   ```sh
   python -m benchmark.run_rules tuning
   ```
   Do **not** re-run `benchmark.freeze` or overwrite `results/rules_heldout.json` unless designing a pre-registered new benchmark split.
