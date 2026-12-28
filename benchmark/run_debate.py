"""Run the debate on one split. This calls a paid API, so it needs --spend.

    python -m benchmark.run_debate heldout --spend

Each star is saved as soon as it finishes, so a stopped run carries on where it
left off and never pays twice for a star.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from exoplanet_swarm.debate import debate
from exoplanet_swarm.lightcurve import prepare
from exoplanet_swarm.models import ClaudeModel, Model
from exoplanet_swarm.rules import FALSE_ALARM
from exoplanet_swarm.search import find_candidate

from .data import read_star, read_stars
from .run_rules import RESULTS, require_frozen, run_record
from .score import compare, score


def run(model: Model, stars: list[dict], path: Path, load=read_star) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            done[row["kepid"]] = row
    for star in stars:
        kepid = star["kepid"]
        if kepid in done:
            continue
        lc = prepare(load(kepid))
        candidate = find_candidate(lc)
        if candidate is None:
            row = {"kepid": kepid, "verdict": FALSE_ALARM, "reason": "no signal, no model called"}
        else:
            row = {"kepid": kepid, **debate(model, lc, candidate).as_dict()}
        with open(path, "a", newline="\n") as f:
            f.write(json.dumps(row) + "\n")
        done[kepid] = row
        print(kepid, "->", row["verdict"], flush=True)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["tuning", "heldout"])
    parser.add_argument("--model", default="claude-opus-5-6")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--spend", action="store_true", help="agree to paid model calls")
    args = parser.parse_args()
    if not args.spend:
        parser.error("this calls a paid API; add --spend to agree")
    rules_path = RESULTS / f"rules_{args.split}.json"
    if not rules_path.exists():
        parser.error(f"run the rule check first: python -m benchmark.run_rules {args.split}")
    if args.split == "heldout":
        require_frozen("rules")
        require_frozen("debate")
    stars = read_stars(args.split)
    name = f"debate_{args.split}_{args.model}_{args.effort}"
    done = run(ClaudeModel(args.model, args.effort), stars, RESULTS / f"{name}.jsonl")

    labels = {s["kepid"]: s["label"] for s in stars}
    verdicts = {k: done[k]["verdict"] for k in labels}
    rules = {r["kepid"]: r["verdict"] for r in json.loads(rules_path.read_text())["stars"]}
    calls = [c for k in labels for c in done[k].get("calls", [])]
    usage = {k: sum(c.get(k, 0) for c in calls) for k in
             ("input_tokens", "cache_write_tokens", "cache_read_tokens", "output_tokens")}
    report = {
        **run_record(f"python -m benchmark.run_debate {args.split} --model {args.model} "
                     f"--effort {args.effort} --spend"),
        "debate": score(verdicts, labels), "rules": score(rules, labels),
        "comparison": compare(verdicts, rules, labels),
        "model_calls": len(calls), "usage": usage,
    }
    (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["comparison"], indent=1))


if __name__ == "__main__":
    main()
