"""The debate with FakeModel. These tests prove the plumbing, not any model's skill."""
import json

import pytest

from exoplanet_swarm.debate import MAX_TOOL_CALLS, debate
from exoplanet_swarm.lightcurve import prepare
from exoplanet_swarm.models import Reply
from exoplanet_swarm.search import build_candidate
from exoplanet_swarm.tools import DESCRIPTIONS, Evidence, rounded
from tests.fake_model import FakeModel, ask, rule, say
from tests.signals import add_dips, quiet_star


@pytest.fixture(scope="module")
def eclipsing_pair():
    """Made-up star with unequal alternate dips."""
    lc = add_dips(quiet_star(), 7.3, 2.0e-3, 0.2, 1.3, every=2, skip=0)
    lc = prepare(add_dips(lc, 7.3, 1.2e-3, 0.2, 1.3, every=2, skip=1))
    return lc, build_candidate(lc, 7.3, 1.3, 0.2)


def test_full_debate_records_evidence_and_verdict(eclipsing_pair):
    model = FakeModel({
        "planet": [ask(("shape", 1)), say("Flat bottom (E2).")],
        "false_alarm": [ask(("odd_even", 1), ("shape", 1)), say("Depths differ (E3).")],
        "judge": [rule("false_alarm", "E3")],
    })
    result = debate(model, *eclipsing_pair)
    assert result.verdict == "false_alarm" and result.cited == ["E3"]
    assert [e["tool"] for e in result.evidence] == ["search", "shape", "odd_even"]
    # The same test asked for twice is measured once and credited to both sides.
    assert result.evidence[1]["asked_by"] == ["planet", "false_alarm"]
    assert result.evidence[2]["result"]["over_rule_threshold"] is True
    assert [c["who"] for c in result.calls] == ["planet"] * 2 + ["false_alarm"] * 2 + ["judge"]


def test_judge_gets_the_whole_log_and_no_tools(eclipsing_pair):
    model = FakeModel({
        "planet": [ask(("odd_even", 1)), say("Nothing to see.")],
        "false_alarm": [say("See the search result (E1).")],
        "judge": [rule("false_alarm", "E2")],
    })
    debate(model, *eclipsing_pair)
    judge_input = model.sent[-1][1]
    # Evidence that hurts the side that asked for it still reaches the judge.
    assert '"odd_even"' in judge_input and "difference_sigma" in judge_input
    assert model.sessions[-1]["role"] == "judge" and model.sessions[-1]["tools"] is None


def test_sides_do_not_see_each_other(eclipsing_pair):
    model = FakeModel({
        "planet": [ask(("shape", 1)), say("SECRET planet argument")],
        "false_alarm": [say("No case.")],
        "judge": [rule("planet", "E1")],
    })
    debate(model, *eclipsing_pair)
    seen = json.dumps([c for role, c in model.sent if role == "false_alarm"])
    assert "SECRET" not in seen and "ingress" not in seen


def test_tool_budget_is_enforced(eclipsing_pair):
    every_test = [(name, f) for name in DESCRIPTIONS for f in (1, 2)]
    model = FakeModel({
        "planet": [ask(*every_test), say("Done.")],
        "false_alarm": [say("No case.")],
        "judge": [rule("planet", "E1")],
    })
    result = debate(model, *eclipsing_pair)
    assert len(result.evidence) == 1 + MAX_TOOL_CALLS["planet"]
    replies = model.sent[1][1]
    assert len(replies) == len(every_test)
    assert replies[-1].is_error and "No measurements left" in replies[-1].text


def test_a_side_that_never_stops_asking_is_cut_off(eclipsing_pair):
    model = FakeModel({
        "planet": [ask(("shape", 1))] * 20,
        "false_alarm": [say("No case.")],
        "judge": [rule("false_alarm", "E1")],
    })
    result = debate(model, *eclipsing_pair)
    assert result.arguments["planet"] == ""
    assert "(no argument given)" in model.sent[-1][1]


def test_invented_evidence_is_pointed_out_to_the_judge(eclipsing_pair):
    model = FakeModel({
        "planet": [say("Proven by E9.")],
        "false_alarm": [say("Weak (E1).")],
        "judge": [rule("false_alarm", "E1")],
    })
    result = debate(model, *eclipsing_pair)
    assert result.unknown_citations["planet"] == ["E9"]
    assert "do not exist: E9" in model.sent[-1][1]


@pytest.mark.parametrize("bad", [
    say("I think it is a planet."), rule("planet"), rule("planet", "E9"),
    rule("maybe", "E1"), say("[]"), Reply(text="", stop="refusal"),
])
def test_unusable_judge_reply_is_retried_once_then_undecided(eclipsing_pair, bad):
    sides = {"planet": [say("Yes.")], "false_alarm": [say("No.")]}
    fixed = debate(FakeModel({**sides, "judge": [bad, rule("planet", "E1")]}), *eclipsing_pair)
    assert fixed.verdict == "planet"
    failed = debate(FakeModel({**sides, "judge": [bad, bad]}), *eclipsing_pair)
    assert failed.verdict == "undecided" and failed.reason


def test_bad_tool_requests_return_an_error(eclipsing_pair):
    evidence = Evidence(*eclipsing_pair)
    for tool, args in [("look_up_star", {"period_factor": 1}), ("shape", {}),
                       ("shape", {"period_factor": 3})]:
        with pytest.raises(ValueError):
            evidence.measure(tool, args, "planet")
    assert len(evidence.entries) == 1


def test_numbers_are_rounded_so_a_star_cannot_be_recognised():
    assert rounded({"p": 3.8867907, "n": 12345, "q": [{"d": 1234.5}]}) == {
        "p": 3.89, "n": 12345, "q": [{"d": 1230.0}]}


def test_doubled_period_makes_unequal_dips_a_second_eclipse(eclipsing_pair):
    # Following up at twice the period should reveal the other star's dip.
    entry = Evidence(*eclipsing_pair).measure(
        "secondary_eclipse", {"period_factor": 2}, "false_alarm")
    assert entry["result"]["phase"] == pytest.approx(0.5, abs=0.01)
    assert entry["result"]["over_rule_threshold"] is True


def test_stopped_benchmark_run_does_not_pay_twice(tmp_path):
    from benchmark.run_debate import run

    raw = add_dips(quiet_star(), 7.3, 2e-3, 0.2, 1.3)
    stars = [{"kepid": "1"}, {"kepid": "2"}]
    path = tmp_path / "run.jsonl"
    script = {"planet": [say("Yes.")], "false_alarm": [say("No.")], "judge": [rule("planet", "E1")]}
    run(FakeModel(script), stars[:1], path, load=lambda kepid: raw)
    model = FakeModel(script)
    done = run(model, stars, path, load=lambda kepid: raw)
    assert set(done) == {"1", "2"} and len(path.read_text().splitlines()) == 2
    assert len(model.sent) == 3
    assert "kepid" not in json.dumps([c for _, c in model.sent])
