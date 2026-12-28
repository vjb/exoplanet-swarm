# Pass mark for the debate

Written before any model call, before any benchmark light curve was downloaded and
before any threshold was tuned.

**Question.** Given the same light curve and the same candidate dip, does a debate
between two agents and a judge label more held-out stars correctly than the fixed
rule check?

**Stars.** The 40 held-out stars in `stars.csv` (20 confirmed planets, 20 false
positives). The 16 tuning stars may be used to adjust rules or prompts. Held-out
stars may not.

**What counts as correct.** The label is the archive's. "Undecided", a refusal or a
broken reply counts as wrong. If the search finds nothing, both sides get
"false alarm" and no model is called.

**The debate passes only if both are true:**

1. it gets at least 5 more of the 40 stars right than the rule check (12.5 points);
2. a one-sided exact McNemar test on the stars where the two disagree gives
   p < 0.05.

One run, first result counts. Repeats may be reported to show how much the answer
varies, but they do not change pass or fail.

If the rule check already gets more than 35 of 40, the debate cannot pass. In that
case it should not be run, and the rules are the answer.

If the debate does not pass, the README must say so.
