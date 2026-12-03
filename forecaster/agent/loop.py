"""One forecasting episode: the agent searches its question's date-bounded corpus, then answers with a probability.

``client`` is anything with an OpenAI-SDK ``chat.completions.create``, so one loop drives vLLM, Nebius and OpenRouter.
"""

import json
import logging

from forecaster.agent.parse import parse_probability
from forecaster.agent.prompt import (
    FINAL_TURN_PROMPT,
    MAX_TURNS,
    NO_SEARCH_SYSTEM_PROMPT,
    READ_MAX_CHARS,
    SEARCH_K,
    SNIPPET_CHARS,
    SYSTEM_PROMPT,
    TOOLS,
    render_question,
)
from forecaster.metrics import brier
from forecaster.retrieval import CorpusIndex
from forecaster.schema import Doc, Question, Trajectory

logger = logging.getLogger(__name__)


def _doc_header(doc: Doc) -> dict:
    return {"title": doc.title, "url": doc.url, "published_date": doc.published_date.isoformat()}


def _error(message: str) -> str:
    return json.dumps({"error": message})


def _run_tool(name: str, raw_arguments: str | None, index: CorpusIndex | None) -> str:
    """The tool message content for one call: JSON results, or a JSON ``{"error": ...}`` the model can read and fix."""
    if index is None:
        return _error("Tools are disabled in this episode; answer from what you know.")
    if name not in ("search", "read"):
        return _error(f"Unknown tool {name!r}; the tools are search(query) and read(url).")
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError:
        return _error(f"Arguments to {name} are not valid JSON.")
    key = "query" if name == "search" else "url"
    value = arguments.get(key) if isinstance(arguments, dict) else None
    if not isinstance(value, str):
        return _error(f"{name} takes one string argument {key!r}.")
    if name == "search":
        return json.dumps(
            [{**_doc_header(d), "snippet": d.text[:SNIPPET_CHARS]} for d in index.search(value, k=SEARCH_K)],
            ensure_ascii=False,
        )
    doc = index.read(value)
    if doc is None:
        return _error(f"No search result has url {value!r}; read only urls that search returned.")
    return json.dumps({**_doc_header(doc), "text": doc.text[:READ_MAX_CHARS]}, ensure_ascii=False)


def _assistant_message(message) -> dict:
    out = {"role": "assistant", "content": message.content or ""}
    reasoning = getattr(message, "reasoning_content", None)
    if reasoning:
        out["reasoning_content"] = reasoning
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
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
) -> Trajectory:
    """Run one episode on ``q`` and return its trajectory; never raises on a model or endpoint failure.

    ``finish`` is ``answer`` (a valid ``<probability>``), ``format_error`` (a final turn without one),
    ``max_turns`` (still calling tools on the last of ``max_turns`` requests, which asks for the answer with
    ``FINAL_TURN_PROMPT`` and ``tool_choice="none"``) or ``error`` (the endpoint failed).
    ``search=False`` is the no-search ablation: no tools are offered and ``index`` is not read.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT if search else NO_SEARCH_SYSTEM_PROMPT},
        {"role": "user", "content": render_question(q)},
    ]
    request = {"model": model, "temperature": temperature, "seed": seed}
    if search:
        request["tools"] = TOOLS
    n_tool_calls = 0
    probability = None
    finish = "max_turns"
    for turn in range(max_turns):
        final = turn == max_turns - 1
        if final and search:
            messages.append({"role": "user", "content": FINAL_TURN_PROMPT})
        try:
            # Reasoning stays in the trajectory for distillation but is not replayed, as chat templates drop it.
            sent = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]
            extra = {"tool_choice": "none"} if final and search else {}
            response = client.chat.completions.create(messages=sent, **request, **extra)
            message = response.choices[0].message
        except Exception as e:
            logger.warning("Episode %s seed %d: request to %s failed: %r", q.id, seed, model, e)
            finish = "error"
            break
        assistant = _assistant_message(message)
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
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": content})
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
