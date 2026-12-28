"""Lock the stars, thresholds and rule code before the held-out stars are run."""
import json

from .run_rules import FROZEN, RESULTS, current_settings

if __name__ == "__main__":
    if (RESULTS / "rules_heldout.json").exists():
        raise SystemExit("the held-out stars were already run; the settings cannot change now")
    FROZEN.write_text(json.dumps(current_settings(), indent=1) + "\n")
    print("written; commit benchmark/frozen.json before the held-out run")
