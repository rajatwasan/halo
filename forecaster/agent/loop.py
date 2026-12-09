"""One forecasting episode: the agent searches its question's date-bounded corpus, then answers with a probability.

``client`` is anything with an OpenAI-SDK ``chat.completions.create``, so one loop drives vLLM, Nebius and OpenRouter.
"""

import ast
import contextlib
import json
import logging
import warnings

from forecaster.agent import tools
from forecaster.agent.parse import parse_probability
from forecaster.agent.prompt import (
    FINAL_TURN_PROMPT,
    MAX_TURNS,
    NO_SEARCH_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    TOOLS,
    render_question,
)
from forecaster.metrics import brier
from forecaster.retrieval import CorpusIndex
from forecaster.schema import Question, Trajectory

logger = logging.getLogger(__name__)

# Halo's ``MALFORMED_LITERAL_ERRORS``: what parsing model-written arguments may raise.
MALFORMED_LITERAL_ERRORS = (SyntaxError, ValueError, TypeError, MemoryError, RecursionError)
TOOL_PARAMETERS = {t["function"]["name"]: list(t["function"]["parameters"]["properties"]) for t in TOOLS}


def _parse_arguments(raw: str) -> dict:
    """Arguments as Halo's ``NativeToolCall`` reads them: JSON, else a Python literal, else nothing."""
    with contextlib.suppress(*MALFORMED_LITERAL_ERRORS):
        try:
            arguments = json.loads(raw or "{}")
        except json.JSONDecodeError:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                arguments = ast.literal_eval(ast.parse(raw.lstrip(" \t"), mode="eval").body)
        return arguments if isinstance(arguments, dict) else {}
    return {}


def _run_tool(name: str, raw_arguments: str, index: CorpusIndex | None) -> str:
    """The tool message for one call, worded as the RL environment's Halo tool registry words it."""
    handlers = {"search": tools.search, "read": tools.read} if index is not None else {}
    if name not in handlers:
        return f"Error: Unknown tool '{name}'. Available tools: {', '.join(sorted(handlers))}"
    declared = TOOL_PARAMETERS[name]
    arguments = _parse_arguments(raw_arguments)
    unknown = [k for k in arguments if k not in declared]
    if unknown:
        return (
            f"Error: {name}: unknown argument {', '.join(map(repr, unknown))}; its arguments are {', '.join(declared)}"
        )
    (key,) = declared
    value = arguments.get(key)
    if value is None:
        return f"Error: {name}: missing a required argument: {key!r}"
    if not isinstance(value, str | int | float):
        return f"Error: {name}: {key} must be a string, got {type(value).__name__}"
    try:
        return handlers[name](index, str(value))
    except tools.ToolError as e:
        return f"Error: {e}"


def _arguments_text(arguments) -> str:
    """Tool-call arguments as the JSON text the API specifies, also when a client hands them over already parsed."""
    return arguments if isinstance(arguments, str) else json.dumps(arguments, default=vars)


def _assistant_message(message) -> dict:
    out = {"role": "assistant", "content": message.content or ""}
    # vLLM names the field ``reasoning``, SGLang and most hosted APIs ``reasoning_content``.
    reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
    if isinstance(reasoning, str) and reasoning:
        out["reasoning_content"] = reasoning
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name or "", "arguments": _arguments_text(tc.function.arguments)},
            }
            for tc in tool_calls
        ]
    return out


def run_episode(
    client,
    model: str,
    q: Question,
    index: CorpusIndex | None,
    seed: int,
    max_turns: int = MAX_TURNS,
    temperature: float = 0.7,
    search: bool = True,
    max_tokens: int | None = None,
    final_nudge: bool = True,
    thinking: bool = True,
    max_tool_calls_per_turn: int | None = None,
) -> Trajectory:
    """Run one episode on ``q`` and return its trajectory; never raises on a model or endpoint failure.

    ``finish`` is ``answer`` (a valid ``<probability>``), ``format_error`` (a final turn without one),
    ``max_turns`` (still calling tools on the last of ``max_turns`` requests, which asks for the answer with
    ``FINAL_TURN_PROMPT`` and ``tool_choice="none"``) or ``error`` (the endpoint failed).
    ``search=False`` is the no-search ablation: no tools are offered and ``index`` is not read.
    ``max_tokens`` caps each turn's generation; without it a turn can run to the client's timeout.
    ``final_nudge=False`` plays the last turn as the RL environment does: no ``FINAL_TURN_PROMPT`` and tools still
    offered, so an agent still calling tools there ends ``max_turns``.
    ``thinking=False`` asks the chat template for no thought channel, and ``max_tool_calls_per_turn`` keeps only
    a turn's first calls, in the message and in what is run: the RL recipe's ``rollout_thinking: false`` and
    ``max_tool_calls_per_turn``.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT if search else NO_SEARCH_SYSTEM_PROMPT},
        {"role": "user", "content": render_question(q)},
    ]
    request = {"model": model, "temperature": temperature, "seed": seed}
    if max_tokens is not None:
        request["max_tokens"] = max_tokens
    if search:
        request["tools"] = TOOLS
    if not thinking:
        request["chat_template_kwargs"] = {"enable_thinking": False}
    n_tool_calls = 0
    probability = None
    finish = "max_turns"
    for turn in range(max_turns):
        final = turn == max_turns - 1
        if final and search and final_nudge:
            messages.append({"role": "user", "content": FINAL_TURN_PROMPT})
        try:
            # Reasoning stays in the trajectory for distillation but is not replayed to the endpoint.
            sent = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]
            extra = {"tool_choice": "none"} if final and search and final_nudge else {}
            response = client.chat.completions.create(messages=sent, **request, **extra)
            message = response.choices[0].message
        except Exception as e:
            logger.warning("Episode %s seed %d: request to %s failed: %r", q.id, seed, model, e)
            finish = "error"
            break
        assistant = _assistant_message(message)
        if max_tool_calls_per_turn is not None and "tool_calls" in assistant:
            assistant["tool_calls"] = assistant["tool_calls"][:max_tool_calls_per_turn]
        messages.append(assistant)
        tool_calls = assistant.get("tool_calls", [])
        if final or not tool_calls:
            # Tool calls on the final turn are not run; a tagged answer beside them still counts.
            probability = parse_probability(assistant["content"])
            finish = "answer" if probability is not None else "max_turns" if tool_calls else "format_error"
            break
        for tc in tool_calls:
            n_tool_calls += 1
            content = _run_tool(tc["function"]["name"], tc["function"]["arguments"], index if search else None)
            messages.append(
                {"role": "tool", "tool_call_id": tc["id"], "name": tc["function"]["name"], "content": content}
            )
    return Trajectory(
        question_id=q.id,
        model=model,
        seed=seed,
        messages=messages,
        probability=probability,
        outcome=q.outcome,
        brier=brier(probability, q.outcome) if probability is not None and q.outcome is not None else None,
        n_tool_calls=n_tool_calls,
        finish=finish,
    )
