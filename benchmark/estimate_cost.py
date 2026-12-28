"""Estimate model calls and tokens for the debate. Calls no model.

Prompt sizes are measured from the real prompts, tool list and tool results on a
made-up star, at 3.5 characters per token. Output length cannot be known before a
real run, so it is an assumption, printed with the result.
"""
from __future__ import annotations

import argparse
import json

from exoplanet_swarm.debate import (
    JUDGE_PROMPT,
    MAX_TOOL_CALLS,
    SIDE_PROMPT,
    SIDES,
    VERDICT_SCHEMA,
)
from exoplanet_swarm.lightcurve import prepare
from exoplanet_swarm.search import build_candidate
from exoplanet_swarm.tools import DESCRIPTIONS, Evidence, tool_specs
from tests.signals import add_dips, quiet_star

CHARS_PER_TOKEN = 3.5
# (measurements per side, asked for one at a time?, output tokens per call)
SCENARIOS = {
    "typical": ({"planet": 3, "false_alarm": 4}, False, 1000),
    "worst": (MAX_TOOL_CALLS, True, 3000),
}


def tokens(*texts: str) -> int:
    return round(sum(map(len, texts)) / CHARS_PER_TOKEN)


def per_star(measurements: dict[str, int], one_at_a_time: bool, output: int) -> dict:
    lc = prepare(add_dips(quiet_star(quarters=6), 7.3, 2e-3))
    evidence = Evidence(lc, build_candidate(lc, 7.3, 1.3, 0.2))
    total = {"calls": 0, "input": 0, "output": 0}

    def call(size: int) -> None:
        total["calls"] += 1
        total["input"] += size
        total["output"] += output

    names = [(n, f) for f in (1, 2) for n in DESCRIPTIONS]
    for side, claim in SIDES.items():
        size = tokens(SIDE_PROMPT.format(claim=claim, limit=MAX_TOOL_CALLS[side]),
                      json.dumps(tool_specs()), json.dumps(evidence.entries[0]))
        call(size)
        results = [tokens(json.dumps(evidence.measure(n, {"period_factor": f}, side)))
                   for n, f in names[:measurements[side]]]
        for batch in ([[r] for r in results] if one_at_a_time else [results]):
            size += output + sum(batch)  # earlier output is sent back each time
            call(size)
    call(tokens(JUDGE_PROMPT, json.dumps(VERDICT_SCHEMA), evidence.as_text()) + 2 * 300)
    if one_at_a_time:  # worst case includes the judge's one retry
        call(tokens(JUDGE_PROMPT, json.dumps(VERDICT_SCHEMA), evidence.as_text()) + 2 * 300)
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stars", type=int, default=40)
    parser.add_argument("--input-price", type=float, help="dollars per million tokens")
    parser.add_argument("--output-price", type=float, help="dollars per million tokens")
    args = parser.parse_args()
    for name, scenario in SCENARIOS.items():
        t = {k: v * args.stars for k, v in per_star(*scenario).items()}
        line = (f"{name}: {args.stars} stars, {t['calls']} calls, {t['input']:,} input tokens, "
                f"{t['output']:,} output tokens (assumes {scenario[2]} output tokens per call)")
        if args.input_price and args.output_price:
            cost = (t["input"] * args.input_price + t["output"] * args.output_price) / 1e6
            line += f", ${cost:.2f} without caching"
        print(line)
