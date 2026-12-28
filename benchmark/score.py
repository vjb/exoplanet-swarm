"""Score verdicts against the published labels, and apply the pass mark."""
from __future__ import annotations

from math import comb

MIN_EXTRA_CORRECT = 5
MAX_P = 0.05


def score(verdicts: dict[str, str], labels: dict[str, str]) -> dict:
    """Counts treat 'planet' as the positive answer. Anything unknown counts as wrong."""
    if verdicts.keys() != labels.keys():
        raise ValueError("every star needs exactly one verdict")
    count = {"tp": 0, "fn": 0, "tn": 0, "fp": 0}
    for star, label in labels.items():
        if label == "planet":
            count["tp" if verdicts[star] == "planet" else "fn"] += 1
        else:
            count["tn" if verdicts[star] == "false_alarm" else "fp"] += 1
    correct = count["tp"] + count["tn"]
    return {**count, "stars": len(labels), "correct": correct, "accuracy": correct / len(labels)}


def mcnemar_one_sided(wins: int, losses: int) -> float:
    """Chance of at least this many wins if each disagreement were a coin toss."""
    n = wins + losses
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2**n


def compare(debate: dict[str, str], rules: dict[str, str], labels: dict[str, str]) -> dict:
    score(debate, labels)
    score(rules, labels)
    right = {s: (debate[s] == lab, rules[s] == lab) for s, lab in labels.items()}
    wins = sum(d and not r for d, r in right.values())
    losses = sum(r and not d for d, r in right.values())
    p = mcnemar_one_sided(wins, losses)
    return {
        "debate_only_right": wins,
        "rules_only_right": losses,
        "extra_correct": wins - losses,
        "p_value": p,
        "passes": wins - losses >= MIN_EXTRA_CORRECT and p < MAX_P,
    }
