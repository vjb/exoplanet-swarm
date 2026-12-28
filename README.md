# Exoplanet Swarm

Finds repeating dips in the brightness of stars watched by NASA's Kepler telescope, then tests whether each dip is a planet or a false alarm.

![Kepler-186: raw brightness by quarter, the same data cleaned, and 16 dips stacked on top of each other](docs/kepler186.png)

*Real Kepler readings of the star Kepler-186, drawn by the command below. The dip repeats every 7.2673 days, which matches the known planet Kepler-186 c.*

## Try it

You need Python 3.10 or newer. No keys or accounts.

```
git clone https://github.com/vjb/exoplanet-swarm
cd exoplanet-swarm
pip install -r requirements.txt
python -m exoplanet_swarm
```

After the install it takes about 15 seconds on a laptop. You should see:

```
Kepler-186: 70,910 readings used over 588 days
Strongest repeating dip: every 7.2673 days, 579 ppm deep, 16 dips seen, signal-to-noise 10.0
  odd_even           ok
  secondary_eclipse  ok
  shape              ok
  quarter_seams      ok
Rule check says: planet
Chart saved to kepler186.png
```

## How it works

When a planet crosses its star, the star dims slightly, once per orbit. Many other things cause dips too: two stars circling each other, light leaking in from a neighbour, or the telescope warming up after a pause.

Kepler turned every three months, so a star's level jumps between quarters. The search first puts each quarter on the same scale and removes slow changes. It then looks for the strongest dip that repeats.

There are two ways to judge that dip. The **rule check** always runs the same four tests with fixed limits. The **debate** gives the same measurements to two opposing agents, who choose which ones to run, and a judge who decides from the results.

```mermaid
flowchart TD
    LC["Star brightness"] --> S["Search: strongest repeating dip"]
    S --> R["Rule check<br/>always runs all four tests"]
    S --> P["Agent: it is a planet<br/>up to 3 measurements"]
    S --> F["Agent: it is a false alarm<br/>up to 6 measurements"]
    subgraph T["Shared measurements"]
        direction LR
        T1["Odd and even dips"]
        T2["Second eclipse"]
        T3["Dip shape"]
        T4["Dips beside data breaks"]
        T5["Depth by quarter"]
    end
    P <--> T
    F <--> T
    T --> L["Numbered evidence log"]
    L --> J["Judge"]
    P -- "argument" --> J
    F -- "argument" --> J
    J --> C["Score against NASA's labels"]
    R --> C
```

The agents never see the star's name or catalogue number, so they can't simply look it up. Whether a real model could still recognise a star from its measurements hasn't been tested. The judge sees every result, including those that hurt the side that asked for them.

To test both fairly, 56 Kepler stars were picked by a written rule, half planets and half false alarms. The rules were adjusted on 16 of them, then locked. The other 40 were run once.

**The rule check got 34 of those 40 right.** It kept all 20 planets and caught 14 of the 20 false alarms.

The debate hasn't been tried on them. To earn its place it must get at least 5 more right than the rules, so 39 of 40, and the gap must be unlikely to be luck. That [pass mark](benchmark/PASS_MARK.md) was set before any of these stars' light curves were downloaded.

## What's real and what's simulated

The Kepler-186 readings, the search and the rule check are real, and so are the star labels, which come from the NASA Exoplanet Archive. The tests mostly use made-up signals, where the right answer is known. The rule check's score comes from real stars. **The debate has only run with a scripted stand-in, never a real AI model, so nothing here shows that agents beat the rules.** Running it on the 40 stars would cost roughly $6 with Claude Opus 5.6, or about $48 if the agents use every step and write at length. Those are estimates, not bills.

## Tests

```
pip install -r requirements-dev.txt
pytest
```

## Limits

- The 40 test stars' data was already on the same computer while the rules were being adjusted. Nothing shows they were used early, but the code didn't prevent it ([details](docs/PROOF.md#the-rule-checks-score)).
- Forty stars is a small test. The true score could plausibly be anywhere from about 71% to 93%.
- "Planet" here means "passed the tests", not a confirmed planet. Six false alarms in the test passed too.
- Brightness alone can't catch every false alarm. For about 18% of comparable ones, NASA's reasons are not visible in the star's own light curve, such as the dip coming from a neighbouring star.
- It reports only the strongest dip, up to a 50-day orbit, and needs to see it three times. Kepler-186 has five known planets and this finds one.
- A star whose own brightness swings by about 2% every few days can hide a small planet.
- A planet that only grazes its star also makes a V-shaped dip and will be called a false alarm.

## More

[Proof for the claims here](docs/PROOF.md) · [Lessons learned](LESSONS.md) · [Guide for coding agents](AGENTS.md) · [Agent skill](.claude/skills/test-vetting-rule/SKILL.md)

## Credits and licence

Data: NASA's Kepler mission, from the MAST archive, and the NASA Exoplanet Archive. The search uses the Box Least Squares method from [Astropy](https://www.astropy.org). MIT licence.
