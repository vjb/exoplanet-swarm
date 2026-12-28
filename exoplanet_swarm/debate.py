"""One agent argues planet, one argues false alarm, a judge decides from the evidence log."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from .lightcurve import LightCurve
from .models import Model, Reply, ToolCall, ToolResult
from .rules import FALSE_ALARM, PLANET
from .search import Candidate
from .tools import Evidence, tool_specs

UNDECIDED = "undecided"
SIDES = {PLANET: "a planet crossing its star", FALSE_ALARM: "a false alarm"}
MAX_TOOL_CALLS = {PLANET: 3, FALSE_ALARM: 6}

SIDE_PROMPT = """\
A search found a repeating dip in the brightness of a star watched by the Kepler \
telescope. You make the case that it is {claim}. Another agent makes the opposite \
case, and a judge decides.

You may request up to {limit} measurements. Choose the ones that matter most for this \
signal; you do not have to use them all. Every result is numbered (E1, E2, ...) and the \
judge sees all of them, including those that hurt your case.

Then write your argument in under 200 words. Cite result numbers for every claim about \
the data. Do not claim anything that was not measured. If the evidence is against your \
side, say how strong it is instead of hiding it."""

JUDGE_PROMPT = """\
A search found a repeating dip in the brightness of a star watched by the Kepler \
telescope. Decide whether it is a planet or a false alarm, such as two eclipsing stars, \
a neighbouring star's light, or an instrument effect.

You get a numbered log of measurements and one argument for each side. Trust the log \
over the arguments. Ignore claims that the log does not support. A test nobody ran is \
missing evidence, not evidence for either side. About half of the stars are planets.

Give your verdict, the result numbers it rests on, and a reason in under 80 words."""

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": [PLANET, FALSE_ALARM]},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "evidence", "reason"],
    "additionalProperties": False,
}


@dataclass
class DebateResult:
    verdict: str
    reason: str
    cited: list[str]
    arguments: dict[str, str]
    unknown_citations: dict[str, list[str]]
    evidence: list[dict]
    calls: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def _log_call(calls: list[dict], who: str, reply: Reply) -> None:
    calls.append({"who": who, "stop": reply.stop, **reply.usage})


def _measure(evidence: Evidence, call: ToolCall, side: str) -> ToolResult:
    try:
        entry = evidence.measure(call.name, call.args, side)
    except ValueError as e:
        return ToolResult(call.id, str(e), is_error=True)
    return ToolResult(call.id, json.dumps({k: entry[k] for k in ("id", "tool", "args", "result")}))


def argue(model: Model, side: str, evidence: Evidence, calls: list[dict]) -> str:
    """Let one side pick its tests, then return its written argument ('' if it fails)."""
    limit = MAX_TOOL_CALLS[side]
    session = model.session(
        role=side,
        system=SIDE_PROMPT.format(claim=SIDES[side], limit=limit),
        tools=tool_specs(),
    )
    # Each side sees only the search result and its own measurements.
    reply = session.send("The search result:\n" + json.dumps(evidence.entries[0]))
    _log_call(calls, side, reply)
    used = 0
    for _ in range(limit + 1):
        if reply.stop != "tool_use":
            break
        results = []
        for call in reply.tool_calls:
            if used < limit:
                used += 1
                results.append(_measure(evidence, call, side))
            else:
                results.append(ToolResult(
                    call.id, "No measurements left. Write your argument now.", is_error=True))
        reply = session.send(results)
        _log_call(calls, side, reply)
    return reply.text.strip() if reply.stop == "end_turn" else ""


def _read_verdict(reply: Reply, known: set[str]) -> tuple[dict | None, str]:
    if reply.stop != "end_turn":
        return None, f"reply stopped early: {reply.stop}"
    try:
        data = json.loads(reply.text)
        verdict, cited, reason = data["verdict"], data["evidence"], data["reason"]
    except (ValueError, KeyError, TypeError):
        return None, "reply was not the requested JSON"
    if verdict not in SIDES:
        return None, "verdict must be planet or false_alarm"
    if not isinstance(cited, list) or not cited or not set(map(str, cited)) <= known:
        return None, f"evidence must list result numbers from the log: {sorted(known)}"
    return {"verdict": verdict, "evidence": [str(c) for c in cited], "reason": str(reason)}, ""


def debate(model: Model, lc: LightCurve, candidate: Candidate) -> DebateResult:
    """The star's name and ID are never passed in, so a model cannot look up the answer."""
    evidence, calls = Evidence(lc, candidate), []
    arguments = {side: argue(model, side, evidence, calls) for side in SIDES}
    known = evidence.ids()
    unknown = {
        side: sorted(set(re.findall(r"\bE\d+\b", text)) - known)
        for side, text in arguments.items()
    }

    case = ["Measurements:", evidence.as_text()]
    for side, text in arguments.items():
        case.append(f"\nArgument for {side}:\n{text or '(no argument given)'}")
        if unknown[side]:
            case.append(f"(Cites results that do not exist: {', '.join(unknown[side])})")
    message = "\n".join(case)
    ruling, problem = None, ""
    for _ in range(2):  # one fresh retry if the reply cannot be used
        session = model.session(role="judge", system=JUDGE_PROMPT, schema=VERDICT_SCHEMA)
        reply = session.send(message)
        _log_call(calls, "judge", reply)
        ruling, problem = _read_verdict(reply, known)
        if ruling:
            break
    ruling = ruling or {"verdict": UNDECIDED, "evidence": [], "reason": problem}
    return DebateResult(ruling["verdict"], ruling["reason"], ruling["evidence"],
                        arguments, unknown, evidence.entries, calls)
