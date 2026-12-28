"""Choose the benchmark stars by a fixed rule. No star is picked by hand.

A star qualifies if
  * it has exactly one entry (KOI) in the table, so one label describes it;
  * that entry is CONFIRMED or FALSE POSITIVE;
  * period 1 to 30 days, depth 200 to 20,000 ppm, signal-to-noise 30 or more,
    and Kepler magnitude 15 or brighter, so the signal can be found in 6 quarters;
  * it was searched in all of quarters 3 to 8.
False positives tend to have shorter periods and deeper dips than planets, which
would let a guesser score well without testing anything. So stars are drawn evenly
from four boxes (period under or over 5 days, depth under or over 700 ppm). In each
box, stars are ordered by a hash of their ID and the first 7 of each label are used:
2 for tuning, 5 held out. The archive's own vetting flags are not read.
"""
from __future__ import annotations

import csv
import hashlib
from collections import Counter
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = HERE / "koi_cumulative_2026-12-28.csv"
STARS = HERE / "stars.csv"
SEED = "exoplanet-swarm-v1"
QUARTERS = range(3, 9)
PERIOD_SPLIT, DEPTH_SPLIT = 5.0, 700.0
TUNING_PER_BOX, HELDOUT_PER_BOX = 2, 5
LABELS = {"CONFIRMED": "planet", "FALSE POSITIVE": "false_alarm"}


def within(row: dict, column: str, low: float, high: float) -> bool:
    return row[column] != "" and low <= float(row[column]) <= high


def qualifies(row: dict) -> bool:
    return (
        row["koi_disposition"] in LABELS
        and within(row, "koi_period", 1, 30)
        and within(row, "koi_depth", 200, 20_000)
        and within(row, "koi_model_snr", 30, float("inf"))
        and within(row, "koi_kepmag", 0, 15)
        # First character is quarter 1. A blank field counts as not searched.
        and all(row["koi_quarters"][q - 1 : q] == "1" for q in QUARTERS)
    )


def hash_order(kepid: str) -> str:
    return hashlib.sha256(f"{SEED}:{kepid}".encode()).hexdigest()


def box(row: dict) -> tuple[bool, bool]:
    return float(row["koi_period"]) >= PERIOD_SPLIT, float(row["koi_depth"]) >= DEPTH_SPLIT


def select(rows: list[dict]) -> list[dict]:
    entries = Counter(r["kepid"] for r in rows)
    pool = [r for r in rows if entries[r["kepid"]] == 1 and qualifies(r)]
    pool.sort(key=lambda r: hash_order(r["kepid"]))
    need = TUNING_PER_BOX + HELDOUT_PER_BOX
    chosen = []
    for disposition, label in LABELS.items():
        for corner in product((False, True), repeat=2):
            group = [r for r in pool
                     if r["koi_disposition"] == disposition and box(r) == corner][:need]
            if len(group) < need:
                raise ValueError(f"only {len(group)} {disposition} stars in box {corner}")
            for i, r in enumerate(group):
                chosen.append({
                    "kepid": r["kepid"],
                    "split": "tuning" if i < TUNING_PER_BOX else "heldout",
                    "label": label,
                    "kepoi_name": r["kepoi_name"],
                    "koi_disposition": disposition,
                    "koi_period": r["koi_period"],
                })
    return sorted(chosen, key=lambda r: (r["split"] != "tuning", hash_order(r["kepid"])))


def read_table(path: Path = TABLE) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    stars = select(read_table())
    with open(STARS, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stars[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(stars)
    print(Counter((s["split"], s["label"]) for s in stars))
