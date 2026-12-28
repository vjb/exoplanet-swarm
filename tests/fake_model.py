"""FakeModel: scripted replies, no AI. It proves the debate's plumbing, not its judgement."""
import json

from exoplanet_swarm.models import Reply, ToolCall


class FakeModel:
    """`script` maps a role to its replies, in order. Everything sent is kept in `sent`."""

    def __init__(self, script):
        self.script = {role: list(replies) for role, replies in script.items()}
        self.sent, self.sessions = [], []

    def session(self, role, system, tools=None, schema=None):
        self.sessions.append({"role": role, "system": system, "tools": tools, "schema": schema})
        return FakeSession(self, role)


class FakeSession:
    def __init__(self, owner, role):
        self.owner, self.role = owner, role

    def send(self, content):
        self.owner.sent.append((self.role, content))
        return self.owner.script[self.role].pop(0)


def ask(*calls):
    """A reply that requests tools: ask(("shape", 1), ("odd_even", 2))."""
    return Reply(stop="tool_use", tool_calls=tuple(
        ToolCall(f"call-{name}-{factor}", name, {"period_factor": factor})
        for name, factor in calls
    ))


def say(text):
    return Reply(text=text)


def rule(verdict, *evidence, reason="Made-up reason."):
    return Reply(text=json.dumps({"verdict": verdict, "evidence": list(evidence),
                                  "reason": reason}))
