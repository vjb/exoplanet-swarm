"""ClaudeModel against a stand-in client. No network, no key, no AI."""
import sys
from types import SimpleNamespace as Obj

from exoplanet_swarm.models import ClaudeModel, ToolResult
from exoplanet_swarm.tools import tool_specs


def reply(stop, *blocks):
    usage = Obj(input_tokens=10, output_tokens=5,
                cache_creation_input_tokens=None, cache_read_input_tokens=3)
    return Obj(stop_reason=stop, content=list(blocks), usage=usage)


def test_conversation_is_only_ever_added_to(monkeypatch):
    first = reply("tool_use", Obj(type="thinking", thinking=""),
                  Obj(type="tool_use", id="t1", name="shape", input={"period_factor": 1}))
    replies = [first, reply("end_turn", Obj(type="text", text="Flat (E2)."))]
    requests = []

    def create(**kwargs):
        requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return replies.pop(0)

    client = Obj(messages=Obj(create=create))
    monkeypatch.setitem(sys.modules, "anthropic", Obj(Anthropic=lambda: client))
    session = ClaudeModel().session("planet", "Argue.", tools=tool_specs())

    asked = session.send("Start")
    assert asked.stop == "tool_use"
    assert [(c.id, c.name, c.args) for c in asked.tool_calls] == [
        ("t1", "shape", {"period_factor": 1})]
    done = session.send([ToolResult("t1", "{}")])
    assert done.text == "Flat (E2)." and done.usage["cache_write_tokens"] == 0

    assert all(t["strict"] for t in requests[0]["tools"])
    earlier, later = requests[0]["messages"], requests[1]["messages"]
    assert later[:1] == earlier
    assert later[1]["content"] is first.content  # thinking goes back untouched
    assert later[2]["content"][0]["tool_use_id"] == "t1"
