# Lessons

**Cleaning can delete the discovery.** The first version dropped every reading more than three standard deviations from normal, above or below. A deep transit is exactly that. Now only upward spikes are dropped. See `flatten` in `exoplanet_swarm/lightcurve.py` and `test_deep_dips_survive_cleaning`.

**Draw the raw data.** The bundled file holds the same hours of quarter 7 twice, at two brightness levels. No test noticed. It was obvious once the chart coloured each quarter. See `slow_copies` in `exoplanet_swarm/lightcurve.py`.

**A formula is not a probability.** The first version turned signal strength into a "planet probability" with `1 - exp(-snr/10)`. Nothing had calibrated it, so it was removed. The code now reports measurements and which limits they cross.

**Tests only help if they run.** Commit `08cae22` changed what the tools returned, but the charts and three tests still expected the old form. Nothing ran the tests on each change, so it went unnoticed. They now run on GitHub.

**A benchmark can leak its answer.** Among qualifying stars, false positives have a median period of 4.4 days and planets 8.2, and their dips are twice as deep, so a guesser could score well without testing anything. Stars are now drawn evenly by period and depth. See `box` in `benchmark/select_stars.py`.
