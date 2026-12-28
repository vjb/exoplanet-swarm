# Working on this code

Searches Kepler light curves for repeating dips and tests whether each is a planet or a false alarm, by fixed rules and by a two-sided debate.

## Map

- `exoplanet_swarm/lightcurve.py` load, scale each quarter, flatten
- `exoplanet_swarm/search.py` find the strongest repeating dip
- `exoplanet_swarm/checks.py` measurements only, no verdicts
- `exoplanet_swarm/rules.py` thresholds and the rule verdict
- `exoplanet_swarm/tools.py` measurements offered to agents, evidence log
- `exoplanet_swarm/debate.py` two sides and a judge
- `exoplanet_swarm/models.py` model interface and the Claude adapter (paid)
- `benchmark/` stars, labels, download, runs, scoring, pass mark
- `tests/signals.py` made-up light curves; `tests/fake_model.py` scripted model
- `.claude/skills/test-vetting-rule/SKILL.md` procedure for testing a new vetting rule without touching held-out stars

## Commands

```
pip install -r requirements-dev.txt
ruff check .
pytest
python -m exoplanet_swarm
python -m benchmark.estimate_cost
```

## Benchmark order

Steps 1 to 4 are done and the rules are final. Step 5 has not been run.

1. `python -m benchmark.data` until nothing is left (about 160 MB, in batches of 30 files)
2. `python -m benchmark.run_rules tuning`, then adjust thresholds if needed
3. `python -m benchmark.freeze rules`, then commit `benchmark/frozen_rules.json`
4. `python -m benchmark.run_rules heldout`, once
5. For the debate, the same with `freeze debate`, then `python -m benchmark.run_debate heldout --spend`, only with the owner's agreement to pay

On GitHub, pushes to the `ci` branch run steps 1 and 2, or steps 1 and 4 once a freeze is committed.

## Rules that must hold

- Never look at held-out results while changing rules, prompts or thresholds.
- Never edit `stars.csv`, `PASS_MARK.md` or a saved result by hand.
- Never give the search, rules or agents a label, a star ID or the archive's vetting flags.
- Never report a probability that has not been calibrated.
- Tests call no model and need no network.

## Making a change

Add a made-up signal with a known answer that fails first, following [`.claude/skills/test-vetting-rule/SKILL.md`](.claude/skills/test-vetting-rule/SKILL.md), then change the code. If a rule changes after the freeze, the held-out run stops on purpose.
