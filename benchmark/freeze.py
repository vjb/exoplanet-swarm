"""Lock everything that could change a verdict before the held-out stars are run.

    python -m benchmark.freeze rules
    python -m benchmark.freeze debate
"""
import argparse
import json

from .run_rules import RESULTS, ROOT, current_settings

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["rules", "debate"])
    part = parser.parse_args().part
    if list(RESULTS.glob(f"{part}_heldout*")):
        raise SystemExit("the held-out stars were already run; the settings cannot change now")
    path = ROOT / "benchmark" / f"frozen_{part}.json"
    path.write_text(json.dumps(current_settings(part), indent=1) + "\n")
    print(f"written; commit {path.name} before the held-out run")
