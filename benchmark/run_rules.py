"""Run the rule check on one split and save every number.

    python -m benchmark.run_rules tuning
    python -m benchmark.run_rules heldout      (only with the frozen settings)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from exoplanet_swarm.lightcurve import prepare
from exoplanet_swarm.rules import DEFAULT, check_star

from .data import STARS, cache_hash, read_star, read_stars
from .score import score

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SAME_SIGNAL = (0.5, 1.0, 2.0)


def text_hash(path: Path) -> str:
    """Hash that does not depend on Windows or Unix line endings."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code_hashes(*names: str) -> dict:
    return {f"exoplanet_swarm/{n}.py": text_hash(ROOT / "exoplanet_swarm" / f"{n}.py")
            for n in names}


def current_settings(part: str = "rules") -> dict:
    """Everything that could change a verdict. `part` is rules or debate."""
    settings = {
        "stars": text_hash(STARS),
        "thresholds": asdict(DEFAULT),
        "code": code_hashes("lightcurve", "search", "checks", "rules"),
    }
    if part == "debate":
        settings["code"].update(code_hashes("tools", "debate", "models"))
    return settings


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def require_frozen(part: str = "rules") -> str:
    """The commit that froze the current settings, or stop."""
    path = f"benchmark/frozen_{part}.json"
    committed = git("show", f"HEAD:{path}")
    if not committed:
        raise SystemExit("no freeze has been committed: run python -m benchmark.freeze, commit")
    if json.loads(committed) != current_settings(part):
        raise SystemExit("stars, thresholds or rule code changed since the committed freeze")
    return git("log", "-1", "--format=%H", "--", path)


def run_record(command: str) -> dict:
    return {
        "command": command,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git("rev-parse", "HEAD"),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "scipy", "astropy")},
        "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["tuning", "heldout"])
    split = parser.parse_args().split
    out = RESULTS / f"rules_{split}.json"
    frozen_in = None
    if split == "heldout":
        frozen_in = require_frozen()
        if out.exists():
            raise SystemExit("the held-out stars were already run; the first result stands")
    rows, stars = [], read_stars(split)
    for star in stars:
        # Only the ID goes in. The label is joined afterwards, for scoring.
        lc = read_star(star["kepid"])
        result = check_star(prepare(lc))
        ratio = result.candidate["period"] / float(star["koi_period"]) if result.candidate else 0
        found = any(abs(ratio / r - 1) < 0.002 for r in SAME_SIGNAL)
        rows.append({"kepid": star["kepid"], "label": star["label"],
                     "quarters": sorted(int(q) for q in set(lc.quarter)),
                     "published_period_found": found, **result.as_dict()})
        print(star["kepid"], star["label"], "->", result.verdict, result.flags, flush=True)
    labels = {r["kepid"]: r["label"] for r in rows}
    summary = score({r["kepid"]: r["verdict"] for r in rows}, labels)
    summary["published_period_found"] = sum(r["published_period_found"] for r in rows)
    RESULTS.mkdir(exist_ok=True)
    record = run_record(f"python -m benchmark.run_rules {split}")
    out.write_text(json.dumps(
        {**record, "frozen_in_commit": frozen_in, "settings": current_settings(),
         "light_curves_sha256": cache_hash(stars), "summary": summary, "stars": rows}, indent=1
    ) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
