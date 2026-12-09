import json
from datetime import date
from types import SimpleNamespace

import pytest

from forecaster.agent import tools
from forecaster.agent.loop import run_episode
from forecaster.agent.prompt import (
    FINAL_TURN_PROMPT,
    MAX_TURNS,
    NO_SEARCH_SYSTEM_PROMPT,
    READ_MAX_CHARS,
    SNIPPET_CHARS,
    TOOLS,
)
from forecaster.retrieval import CorpusIndex
from forecaster.schema import Doc
from forecaster.tests.scripted_client import ScriptedClient, tool_call, turn


@pytest.fixture
def fed(questions, docs):
    q = next(q for q in questions if q.id == "pm-001")
    return q, CorpusIndex([d for d in docs if d.question_id == q.id], cutoff=q.forecast_date)


def _tool_messages(traj):
    return [m for m in traj.messages if m["role"] == "tool"]


def test_loop_executes_search_then_answers(fed):
    q, index = fed
    client = ScriptedClient(
        [
            turn(tool_calls=[tool_call("search", {"query": "fed rate cut march"})]),
            turn(tool_calls=[tool_call("read", {"url": "https://example.com/fed-day-before"}, "call_1")]),
            turn("Futures price a low chance.\n<probability>0.18</probability>"),
        ]
    )
    traj = run_episode(client, "m", q, index, seed=3)

    assert traj.finish == "answer"
    assert traj.probability == 0.18
    assert traj.outcome == 0
    assert traj.brier == pytest.approx(0.18**2)
    assert traj.n_tool_calls == 2
    assert (traj.question_id, traj.model, traj.seed) == ("pm-001", "m", 3)

    # Byte-identical to what the RL environment returns for the same calls.
    search_result, read_result = (m["content"] for m in _tool_messages(traj))
    assert search_result == tools.search(index, "fed rate cut march")
    assert read_result == tools.read(index, "https://example.com/fed-day-before")
    assert "url: https://example.com/fed-holds-january" in search_result
    assert _tool_messages(traj)[1]["tool_call_id"] == "call_1"

    first = client.requests[0]
    assert first["tools"] == TOOLS and first["seed"] == 3 and first["model"] == "m"
    assert [m["role"] for m in first["messages"]] == ["system", "user"]
    assert "outcome" not in first["messages"][1]["content"].lower()
    # Every later request carries the full history, tool results included.
    assert [m["role"] for m in client.requests[2]["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]


def test_loop_truncates_snippets_and_read_text(questions):
    q = questions[0]
    long = Doc(q.id, "big", "https://example.com/big", "fed", date(2026, 2, 1), "fed " * 10_000, "q", "gdelt")
    client = ScriptedClient(
        [
            turn(tool_calls=[tool_call("search", {"query": "fed"})]),
            turn(tool_calls=[tool_call("read", {"url": long.url})]),
            turn("<probability>0.5</probability>"),
        ]
    )
    traj = run_episode(client, "m", q, CorpusIndex([long], cutoff=q.forecast_date), seed=0)
    search_result, read_result = (m["content"] for m in _tool_messages(traj))
    assert f"snippet: {'fed ' * (SNIPPET_CHARS // 4)}"[:-1] in search_result
    assert read_result.endswith("\n\n" + ("fed " * 10_000)[:READ_MAX_CHARS])


def test_loop_handles_empty_search(questions):
    q = questions[0]
    client = ScriptedClient(
        [
            turn(tool_calls=[tool_call("search", {"query": "anything"})]),
            turn("Nothing found, falling back to the base rate.\n<probability>0.3</probability>"),
        ]
    )
    traj = run_episode(client, "m", q, CorpusIndex([], cutoff=q.forecast_date), seed=0)
    assert _tool_messages(traj)[0]["content"] == tools.NO_RESULTS
    assert traj.finish == "answer" and traj.probability == 0.3


def test_loop_read_of_dropped_doc_is_tool_error(fed):
    q, index = fed
    # Published on the forecast date: the index dropped it, so read must not leak its text.
    client = ScriptedClient(
        [
            turn(tool_calls=[tool_call("read", {"url": "https://example.com/fed-on-forecast-date"})]),
            turn("<probability>0.2</probability>"),
        ]
    )
    traj = run_episode(client, "m", q, index, seed=0)
    assert _tool_messages(traj)[0]["content"] == (
        "Error: no document at 'https://example.com/fed-on-forecast-date'; read takes a url returned by search"
    )


def test_loop_max_turns_sets_finish(fed):
    q, index = fed
    client = ScriptedClient(lambda _: turn(tool_calls=[tool_call("search", {"query": "fed"})]))
    traj = run_episode(client, "m", q, index, seed=0, max_turns=4)
    assert traj.finish == "max_turns"
    assert traj.probability is None and traj.brier is None
    # Calls made on the final turn, where tools are refused, are not run.
    assert len(client.requests) == 4 and traj.n_tool_calls == 3
    assert [m["role"] for m in traj.messages[-2:]] == ["user", "assistant"]


def test_loop_final_turn_asks_for_the_answer_without_tools(fed):
    q, index = fed
    client = ScriptedClient(
        lambda kw: (
            turn("<probability>0.3</probability>")
            if kw.get("tool_choice") == "none"
            else turn(tool_calls=[tool_call("search", {"query": "fed"})])
        )
    )
    traj = run_episode(client, "m", q, index, seed=0, max_turns=3)
    assert traj.finish == "answer" and traj.probability == 0.3 and traj.n_tool_calls == 2
    *earlier, last = client.requests
    assert all("tool_choice" not in r for r in earlier)
    assert last["tools"] == TOOLS and last["tool_choice"] == "none"
    assert last["messages"][-1] == {"role": "user", "content": FINAL_TURN_PROMPT}
    assert FINAL_TURN_PROMPT not in json.dumps(earlier)


def test_loop_answer_before_final_turn_gets_no_nudge(fed):
    q, index = fed
    client = ScriptedClient([turn("<probability>0.3</probability>")])
    traj = run_episode(client, "m", q, index, seed=0)
    assert FINAL_TURN_PROMPT not in json.dumps(traj.messages)


def test_loop_default_max_turns(fed):
    q, index = fed
    client = ScriptedClient(lambda _: turn(tool_calls=[tool_call("search", {"query": "fed"})]))
    run_episode(client, "m", q, index, seed=0)
    assert len(client.requests) == MAX_TURNS


# The wording Halo's NativeToolRegistry gives the RL policy for the same malformed calls.
@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (tool_call("search", "{not json"), "Error: search: missing a required argument: 'query'"),
        (tool_call("search", {"q": "fed"}), "Error: search: unknown argument 'q'; its arguments are query"),
        (tool_call("search", "[1, 2]"), "Error: search: missing a required argument: 'query'"),
        (tool_call("search", {"query": ["fed"]}), "Error: search: query must be a string, got list"),
        (tool_call("read", {"url": 7}), "Error: no document at '7'; read takes a url returned by search"),
        (tool_call("browse", {"url": "x"}), "Error: Unknown tool 'browse'. Available tools: read, search"),
        (tool_call("search", {"query": "x", "k": 5}), "Error: search: unknown argument 'k'; its arguments are query"),
        (tool_call("search", "1" * 5000), "Error: search: missing a required argument: 'query'"),
        (tool_call("search", "[" * 50_000), "Error: search: missing a required argument: 'query'"),
        (tool_call("search", "  \n {'query': 'fed'}"), "Error: search: missing a required argument: 'query'"),
    ],
)
def test_loop_malformed_tool_args_returns_tool_error(fed, call, expected):
    q, index = fed
    client = ScriptedClient([turn(tool_calls=[call]), turn("<probability>0.4</probability>")])
    traj = run_episode(client, "m", q, index, seed=0)
    (result,) = _tool_messages(traj)
    assert result["content"] == expected
    assert result["tool_call_id"] == call.id
    assert traj.finish == "answer" and traj.probability == 0.4


def test_loop_repairs_python_literal_arguments_like_halo(fed):
    q, index = fed
    client = ScriptedClient(
        [turn(tool_calls=[tool_call("search", "{'query': 'fed rate',}")]), turn("<probability>0.4</probability>")]
    )
    traj = run_episode(client, "m", q, index, seed=0)
    assert _tool_messages(traj)[0]["content"] == tools.search(index, "fed rate")


@pytest.mark.parametrize("content", ["I think 70%", "<probability>1.3</probability>", "", None])
def test_loop_format_error_when_no_probability(fed, content):
    q, index = fed
    traj = run_episode(ScriptedClient([turn(content)]), "m", q, index, seed=0)
    assert traj.finish == "format_error"
    assert traj.probability is None and traj.brier is None


def test_loop_client_failure_sets_error(fed):
    q, index = fed

    def fail(_):
        raise ConnectionError("endpoint down")

    traj = run_episode(ScriptedClient(fail), "m", q, index, seed=0)
    assert traj.finish == "error" and traj.probability is None


def test_loop_unresolved_question_has_no_brier(questions):
    q = next(q for q in questions if q.outcome is None)
    traj = run_episode(
        ScriptedClient([turn("<probability>0.6</probability>")]), "m", q, CorpusIndex([], q.forecast_date), 0
    )
    assert traj.probability == 0.6 and traj.outcome is None and traj.brier is None


def test_no_search_ablation_sends_no_tools(fed):
    q, _ = fed
    client = ScriptedClient([turn("<probability>0.25</probability>")])
    traj = run_episode(client, "m", q, None, seed=0, search=False)
    (request,) = client.requests
    assert "tools" not in request
    assert request["messages"][0]["content"] == NO_SEARCH_SYSTEM_PROMPT
    assert "search(" not in NO_SEARCH_SYSTEM_PROMPT and "<probability>" in NO_SEARCH_SYSTEM_PROMPT
    assert traj.finish == "answer" and traj.n_tool_calls == 0


def test_no_search_ablation_refuses_stray_tool_calls(fed):
    q, _ = fed
    client = ScriptedClient(
        [turn(tool_calls=[tool_call("search", {"query": "fed"})]), turn("<probability>0.25</probability>")]
    )
    traj = run_episode(client, "m", q, None, seed=0, search=False)
    assert _tool_messages(traj)[0]["content"] == "Error: Unknown tool 'search'. Available tools: "
    assert traj.probability == 0.25


def test_loop_keeps_reasoning_in_trajectory_but_never_sends_it(fed):
    q, index = fed
    client = ScriptedClient(
        [
            turn(tool_calls=[tool_call("search", {"query": "fed"})], reasoning="Check the futures."),
            turn("<probability>0.2</probability>", reasoning="Futures say low."),
        ]
    )
    traj = run_episode(client, "m", q, index, seed=0)
    assert [m.get("reasoning_content") for m in traj.messages if m["role"] == "assistant"] == [
        "Check the futures.",
        "Futures say low.",
    ]
    assert all("reasoning_content" not in m for r in client.requests for m in r["messages"])


def test_loop_final_turn_answer_beside_a_tool_call_counts(fed):
    q, index = fed
    client = ScriptedClient(
        lambda kw: (
            turn("<probability>0.35</probability>", tool_calls=[tool_call("search", {"query": "x"})])
            if kw.get("tool_choice") == "none"
            else turn(tool_calls=[tool_call("search", {"query": "fed"})])
        )
    )
    traj = run_episode(client, "m", q, index, seed=0, max_turns=2)
    assert traj.finish == "answer" and traj.probability == 0.35 and traj.n_tool_calls == 1


def test_loop_takes_already_parsed_arguments(fed):
    q, index = fed
    call = tool_call("search", "{}")
    call.function.arguments = SimpleNamespace(query="fed rate")
    traj = run_episode(
        ScriptedClient([turn(tool_calls=[call]), turn("<probability>0.4</probability>")]), "m", q, index, 0
    )
    assert _tool_messages(traj)[0]["content"] == tools.search(index, "fed rate")


def test_loop_tool_messages_carry_the_tool_name(fed):
    q, index = fed
    nameless = tool_call("search", {"query": "fed"})
    nameless.function.name = None
    client = ScriptedClient(
        [turn(tool_calls=[tool_call("search", {"query": "fed"}), nameless]), turn("<probability>0.4</probability>")]
    )
    first, second = _tool_messages(run_episode(client, "m", q, index, seed=0))
    assert first["name"] == "search"
    assert second["content"] == "Error: Unknown tool ''. Available tools: read, search"


def test_loop_reads_vllm_reasoning_field(fed):
    q, index = fed
    message = turn("<probability>0.2</probability>")
    message.choices[0].message.reasoning = "vLLM names it reasoning."
    traj = run_episode(ScriptedClient([message]), "m", q, index, seed=0)
    assert traj.messages[-1]["reasoning_content"] == "vLLM names it reasoning."


@pytest.mark.parametrize("cap", [None, 512])
def test_max_tokens_is_sent_only_when_set(fed, cap):
    q, _ = fed
    client = ScriptedClient([turn("<probability>0.5</probability>")])
    run_episode(client, "m", q, None, 0, search=False, max_tokens=cap)
    assert client.requests[0].get("max_tokens") == cap
    assert ("max_tokens" in client.requests[0]) is (cap is not None)


def test_without_the_final_nudge_the_last_turn_is_sent_as_the_rl_environment_sends_it(fed):
    q, index = fed
    calls = [turn(tool_calls=[tool_call("search", {"query": "fed"})]) for _ in range(5)]
    client = ScriptedClient([*calls, turn("Low.\n<probability>0.2</probability>")])
    traj = run_episode(client, "m", q, index, 0, final_nudge=False)
    assert traj.finish == "answer"
    last = client.requests[-1]
    assert "tool_choice" not in last and last["tools"] == TOOLS
    assert all(m["content"] != FINAL_TURN_PROMPT for m in last["messages"] if m["role"] == "user")


@pytest.mark.parametrize("thinking", [True, False])
def test_thinking_off_is_sent_to_the_chat_template_on_every_turn(fed, thinking):
    q, index = fed
    script = [turn(tool_calls=[tool_call("search", {"query": "fed"})]), turn("<probability>0.5</probability>")]
    client = ScriptedClient(script)
    run_episode(client, "m", q, index, 0, thinking=thinking)
    assert len(client.requests) == 2
    for request in client.requests:
        assert request.get("chat_template_kwargs") == (None if thinking else {"enable_thinking": False})


def test_calls_past_the_per_turn_cap_are_neither_run_nor_kept(fed):
    q, index = fed
    three = [tool_call("search", {"query": f"fed {i}"}, call_id=f"call_{i}") for i in range(3)]
    client = ScriptedClient([turn(tool_calls=three), turn("<probability>0.5</probability>")])
    traj = run_episode(client, "m", q, index, 0, max_tool_calls_per_turn=2)
    assert traj.n_tool_calls == 2
    assert [tc["id"] for tc in traj.messages[2]["tool_calls"]] == ["call_0", "call_1"]
    assert [m["tool_call_id"] for m in traj.messages if m["role"] == "tool"] == ["call_0", "call_1"]
    # The next request replays only the calls that got a result.
    assert len(client.requests[1]["messages"][2]["tool_calls"]) == 2


def test_without_a_cap_every_call_of_a_turn_is_run(fed):
    q, index = fed
    three = [tool_call("search", {"query": f"fed {i}"}, call_id=f"call_{i}") for i in range(3)]
    client = ScriptedClient([turn(tool_calls=three), turn("<probability>0.5</probability>")])
    assert run_episode(client, "m", q, index, 0).n_tool_calls == 3
