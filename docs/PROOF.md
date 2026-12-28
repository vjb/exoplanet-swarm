# What backs each claim

Checked on 2026-12-27 unless noted.

| Claim | Evidence | Check it yourself |
|---|---|---|
| Finds a known planet's period in real data | `test_real_kepler186_sample_gives_a_published_period`. Found 7.2673 days; the archive lists 7.267302 for Kepler-186 c | `python -m exoplanet_swarm` |
| Finds planted signals across quarters at different levels | `test_finds_a_planted_period_across_quarters`, three periods, made-up data | `pytest tests/test_search.py` |
| Each quarter is scaled separately | `test_each_quarter_is_normalised_on_its_own`, and the same on the real sample | `pytest tests/test_lightcurve.py` |
| Deep dips survive cleaning | `test_deep_dips_survive_cleaning` | same |
| Each rule catches its false alarm and passes a clean planet | `tests/test_rules.py`, made-up signals. Limits are in `Thresholds` in `exoplanet_swarm/rules.py` | `pytest tests/test_rules.py` |
| Stars were chosen by a rule | `benchmark/select_stars.py`. A test checks that `stars.csv` is exactly its output | `python benchmark/select_stars.py` |
| Labels are NASA's | `benchmark/koi_cumulative_2026-12-28.csv`, the raw reply to the query in `benchmark/koi_query.py`. Table: KOI cumulative. Fetched 2026-12-28 04:40 UTC | `python benchmark/koi_query.py new.csv` |
| Stars and pass mark came before the download and tuning | The commit "Choose the benchmark stars and set the pass mark" comes before the download code | `git log -- benchmark` |
| Held-out stars can't be run with unfrozen settings | `test_heldout_run_needs_a_committed_unchanged_freeze` | `python -m benchmark.run_rules heldout` stops |
| The judge sees all evidence, sides have limits, bad replies count as undecided | `tests/test_debate.py`, using `FakeModel`. This proves the plumbing, not any model's judgement | `pytest tests/test_debate.py` |
| About 18% of comparable false alarms are not visible in the light curve | 77 of 426, from the query below | paste it into the archive's TAP service |

## Not measured yet

- The rule check's score on the tuning and held-out stars.
- The debate with any real model, and so whether it beats the rules.
- The Claude adapter, `ClaudeModel` in `exoplanet_swarm/models.py`, has never been called.

Results will be saved in `results/` with the command, date, commit, package versions and a fingerprint of the data.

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
