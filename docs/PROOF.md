# What backs each claim

Checked on 2026-12-28.

| Claim | Evidence | Check it yourself |
|---|---|---|
| Finds a known planet's period in real data | `test_real_kepler186_sample_gives_a_published_period`. Found 7.2673 days; the archive lists 7.267302 for Kepler-186 c | `python -m exoplanet_swarm` |
| The rule check got 34 of 40 held-out stars right | `results/rules_heldout.json`, raw output of the only run, 2026-12-28. Details below | see "Repeat the held-out run" |
| Finds planted signals across quarters at different levels | `test_finds_a_planted_period_across_quarters`, three periods, made-up data | `pytest tests/test_search.py` |
| Each quarter is scaled separately | `test_each_quarter_is_normalised_on_its_own`, and the same on the real sample | `pytest tests/test_lightcurve.py` |
| Deep dips survive cleaning | `test_deep_dips_survive_cleaning` | same |
| Each rule catches its false alarm and passes a clean planet | `tests/test_rules.py`, made-up signals. Limits are in `Thresholds` in `exoplanet_swarm/rules.py` | `pytest tests/test_rules.py` |
| Stars were chosen by a rule | `benchmark/select_stars.py`. A test checks that `stars.csv` is exactly its output | `python benchmark/select_stars.py` |
| Labels are NASA's | `benchmark/koi_cumulative_2026-12-28.csv`, the raw reply to the query in `benchmark/koi_query.py`. Table: KOI cumulative. Fetched 2026-12-28 04:40 UTC | `python benchmark/koi_query.py new.csv` |
| Stars and pass mark came before the download and tuning | The commit "Choose the benchmark stars and set the pass mark" comes before the download code | `git log -- benchmark` |
| Held-out stars can't be run with unfrozen settings | `test_heldout_run_needs_a_committed_unchanged_freeze` | `pytest tests/test_benchmark.py` |
| The judge sees all evidence, sides have limits, bad replies count as undecided | `tests/test_debate.py`, using `FakeModel`. This proves the plumbing, not any model's judgement | `pytest tests/test_debate.py` |
| A fast-varying star can hide a planet | `test_known_limit_a_planet_hidden_by_a_fast_varying_star`, marked as an expected failure: a 2% swing every 5 days | `pytest tests/test_search.py` |
| Cost of a debate run | `benchmark/estimate_cost.py`. Reply lengths are assumed: 1,000 tokens a call for the low figure, 3,000 for the high one. Not a hard ceiling | `python -m benchmark.estimate_cost` |
| About 18% of comparable false alarms are not visible in the light curve | 77 of 426, from the query below | paste it into the archive's TAP service |

## The rule check's score

| Stars | Right | Planets kept | False alarms caught |
|---|---|---|---|
| 16 tuning, first round | 13 | 7 of 8 | 6 of 8 |
| 16 tuning, second round | 16 | 8 of 8 | 8 of 8 |
| **40 held out, one run** | **34 (85%)** | **20 of 20** | **14 of 20** |

The tuning score is not a measure of accuracy, because the rules were adjusted on those stars. After the first round two things changed: how slow brightness changes are smoothed, and the limit for a V-shaped dip, from 16 to 9.

The rules were frozen in commit `04d1fe5`, and the held-out run was made from that commit. The 95% range for 34 of 40 is about 71% to 93% (Wilson interval). The search found the published period, or half or double it, for 39 of 40.

Were the 40 stars really unseen? The download fetches all 56 stars together, so their data was on the same computer while the rules were being adjusted, and only the scoring command was locked. The private command log of the AI assistant that did the work was searched afterwards. Every star it names during tuning is one of the 16, and results from the 40 first appear after the freeze. That log isn't published, so this part can't be checked from outside.

Six false alarms were called planets: 5385439, 5982353, 7449844, 8912730, 10920086 and 11769801. The rules were not changed afterwards.

### Repeat the held-out run

The command refuses to run while a result exists. In a spare clone:

```
python -m benchmark.data
rm results/rules_heldout.json
python -m benchmark.run_rules heldout
```

The first command fetches 30 files at a time, so repeat it until nothing is left. The saved file records the package versions and a fingerprint of the light curves.

## Not measured

- The debate with any real model, and so whether it beats the rules.
- The Claude adapter, `ClaudeModel` in `exoplanet_swarm/models.py`, against the real service. `tests/test_claude_adapter.py` uses a stand-in.

## The 18% query

Run on 2026-12-28 UTC. It counts false positives similar to the benchmark's that have neither the "not transit-like" nor the "stellar eclipse" flag. The flags are used only for this count. They are not in the saved table and nothing in the code reads them.

```sql
select koi_disposition, koi_fpflag_nt, koi_fpflag_ss, koi_fpflag_co, koi_fpflag_ec, count(*) as n
from cumulative
where koi_period between 1 and 30 and koi_depth between 200 and 20000
  and koi_model_snr >= 30 and koi_kepmag <= 15
  and kepid in (select kepid from cumulative group by kepid having count(*) = 1)
group by koi_disposition, koi_fpflag_nt, koi_fpflag_ss, koi_fpflag_co, koi_fpflag_ec
```

## About the labels

Many of the archive's labels come from automatic vetting that uses tests like the ones here. That may favour the rule check.
