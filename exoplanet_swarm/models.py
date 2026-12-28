"""What the debate needs from a language model, and an adapter for Claude."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    text: str
    is_error: bool = False


@dataclass(frozen=True)
class Reply:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    stop: str = "end_turn"  # "tool_use", "end_turn", or why it stopped early
    usage: dict = field(default_factory=dict)


class Session(Protocol):
    def send(self, content: str | list[ToolResult]) -> Reply: ...


class Model(Protocol):
    def session(
        self, role: str, system: str, tools: list[dict] | None = None, schema: dict | None = None
    ) -> Session: ...


class ClaudeModel:
    """Calls the paid Anthropic API. Not used by any test, and never run so far."""

    def __init__(self, model: str = "claude-opus-5-6", effort: str = "medium") -> None:
        import anthropic

        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort

    def session(self, role, system, tools=None, schema=None) -> ClaudeSession:
        return ClaudeSession(self, system, tools, schema)


class ClaudeSession:
    def __init__(self, owner: ClaudeModel, system: str, tools, schema) -> None:
        self.owner, self.messages = owner, []
        output = {"effort": owner.effort}
        if schema:
            output["format"] = {"type": "json_schema", "schema": schema}
        self.params = {
            "model": owner.model, "max_tokens": 16000, "system": system,
            "output_config": output, "cache_control": {"type": "ephemeral"},
        }
        if tools:
            self.params["tools"] = [{**t, "strict": True} for t in tools]

    def send(self, content: str | list[ToolResult]) -> Reply:
        if not isinstance(content, str):
            content = [
                {"type": "tool_result", "tool_use_id": r.call_id, "content": r.text,
                 "is_error": r.is_error}
                for r in content
            ]
        self.messages.append({"role": "user", "content": content})
        # No fallback model: a benchmark must not switch models without saying so.
        reply = self.owner.client.messages.create(messages=self.messages, **self.params)
        # Sent back unchanged next time, thinking blocks included, as the API requires.
        self.messages.append({"role": "assistant", "content": reply.content})
        u = reply.usage
        return Reply(
            text="".join(b.text for b in reply.content if b.type == "text"),
            tool_calls=tuple(
                ToolCall(b.id, b.name, dict(b.input)) for b in reply.content
                if b.type == "tool_use"
            ),
            stop=reply.stop_reason,
            usage={
                "input_tokens": u.input_tokens,
                "cache_write_tokens": u.cache_creation_input_tokens or 0,
                "cache_read_tokens": u.cache_read_input_tokens or 0,
                "output_tokens": u.output_tokens,
            },
        )
