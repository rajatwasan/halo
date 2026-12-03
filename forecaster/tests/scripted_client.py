"""A scripted stand-in for an OpenAI-compatible client: replays canned assistant turns and records every request."""

import json
from types import SimpleNamespace


def tool_call(name: str, arguments: dict | str, call_id: str = "call_0") -> SimpleNamespace:
    args = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=name, arguments=args))


def turn(content: str | None = None, tool_calls: list | None = None, reasoning: str | None = None) -> SimpleNamespace:
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
    if reasoning is not None:
        message.reasoning_content = reasoning
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


class ScriptedClient:
    """``script`` is a list of turns, or a callable ``(request_kwargs) -> turn`` for unbounded replies."""

    def __init__(self, script):
        self._script = script
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))
        if callable(self._script):
            return self._script(kwargs)
        return self._script[len(self.requests) - 1]
