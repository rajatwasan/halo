import json
import re

import pytest

from forecaster.eval import run_eval
from forecaster.tests.conftest import FIXTURES
from forecaster.tests.scripted_client import ScriptedClient, tool_call, turn

QUESTIONS = str(FIXTURES / "questions.jsonl")
CORPUS = str(FIXTURES / "corpus.jsonl")


def _forecaster(kwargs):
    """Search once, then answer 0.2 + 0.1 * seed: deterministic per seed so the aggregates are checkable."""
    if len(kwargs["messages"]) == 2 and "tools" in kwargs:
        return turn(tool_calls=[tool_call("search", {"query": "fed rate cut starship launch"})])
    return turn(f"<probability>{0.2 + 0.1 * kwargs['seed']:.1f}</probability>")


@pytest.fixture
def client():
    return ScriptedClient(_forecaster)


def test_run_eval_writes_summary_with_three_seeds(tmp_path, client):
    summary = run_eval.main(
        "org/model", "http://unused/v1", QUESTIONS, CORPUS, seeds=[0, 1, 2], out=str(tmp_path), client=client
    )
    run_dir = tmp_path / "org__model"
    for seed in (0, 1, 2):
        lines = (run_dir / f"trajectories_seed{seed}.jsonl").read_text().splitlines()
        assert len(lines) == 6
        assert {json.loads(line)["seed"] for line in lines} == {seed}
    assert json.loads((run_dir / "summary.json").read_text()) == summary

    # Five fixture questions are resolved; the fresh one is forecast but not scored.
    assert [s["n"] for s in summary["overall"]["per_seed"]] == [5, 5, 5]
    briers = [s["brier"] for s in summary["overall"]["per_seed"]]
    # Outcomes 0,1,1,0,0 against p = 0.2/0.3/0.4.
    expected = [(3 * p**2 + 2 * (1 - p) ** 2) / 5 for p in (0.2, 0.3, 0.4)]
    assert briers == pytest.approx(expected)
    assert summary["overall"]["mean"]["brier"] == pytest.approx(sum(expected) / 3)
    assert summary["overall"]["std"]["brier"] == pytest.approx(
        (sum((b - sum(expected) / 3) ** 2 for b in expected) / 3) ** 0.5
    )
    assert summary["overall"]["mean"]["market_brier"] is not None

    assert set(summary["by_source"]) == {"polymarket", "kalshi", "manifold", "metaculus"}
    assert summary["by_source"]["polymarket"]["per_seed"][0]["n"] == 2
    assert set(summary["by_category"]) == {"economics", "science", "commodities"}
    assert summary["by_category"]["economics"]["per_seed"][0]["n"] == 2

    assert summary["n_questions"] == 6
    # pm-001 keeps two docs and pm-003 one; every other question has nothing before its forecast date.
    assert summary["n_empty_corpus"] == 4
    assert summary["finish_counts"] == {"answer": 18}
    assert summary["config"]["seeds"] == [0, 1, 2] and summary["config"]["search"] is True


def test_run_eval_never_sends_a_doc_on_or_after_forecast_date(tmp_path, client):
    run_eval.main("m", "http://unused/v1", QUESTIONS, CORPUS, seeds=[0], out=str(tmp_path), client=client)
    sent = " ".join(json.dumps(r["messages"]) for r in client.requests)
    tool_text = "\n".join(m["content"] for r in client.requests for m in r["messages"] if m["role"] == "tool")
    dates = re.findall(r"published: (\S+)", tool_text)
    assert dates and all(d < "2026-03-01" or d == "2026-08-30" for d in dates)
    assert "fed-on-forecast-date" not in sent and "fed-decision" not in sent and "undated" not in sent


def test_no_search_ablation_sends_no_tools(tmp_path, client):
    summary = run_eval.main(
        "m", "http://unused/v1", QUESTIONS, CORPUS, seeds=[0], out=str(tmp_path), client=client, search=False
    )
    assert client.requests and all("tools" not in r for r in client.requests)
    assert (tmp_path / "m-no-search" / "summary.json").exists()
    assert summary["config"]["search"] is False
    assert summary["overall"]["mean"]["mean_tool_calls"] == 0


def test_run_eval_counts_format_failures(tmp_path):
    client = ScriptedClient(lambda _: turn("I'd say about 70%"))
    summary = run_eval.main("m", "http://unused/v1", QUESTIONS, CORPUS, seeds=[0], out=str(tmp_path), client=client)
    overall = summary["overall"]["per_seed"][0]
    assert overall["n_valid"] == 0 and overall["format_fail_rate"] == 1.0
    assert overall["brier_strict"] == pytest.approx(0.25)
    assert summary["finish_counts"] == {"format_error": 6}


def test_cli_parses_eval_command(monkeypatch):
    captured = {}
    monkeypatch.setattr(run_eval, "main", lambda **kw: captured.update(kw) or {})
    run_eval.cli(
        [
            "--model", "google/gemma-4-26B-A4B-it", "--base-url", "http://localhost:8000/v1",
            "--questions", "q.jsonl", "--corpus", "c.jsonl", "--seeds", "0", "1", "2", "--no-search",
        ]
    )  # fmt: skip
    assert captured["model"] == "google/gemma-4-26B-A4B-it"
    assert captured["seeds"] == [0, 1, 2]
    assert captured["search"] is False
    assert captured["concurrency"] == 32
    assert captured["thinking"] is True and captured["max_tool_calls_per_turn"] is None


def test_rl_settings_reach_every_request_and_the_summary(tmp_path, client, monkeypatch):
    captured = {}
    monkeypatch.setattr(run_eval, "main", lambda **kw: captured.update(kw) or {})
    run_eval.cli(
        [
            "--model", "m", "--base-url", "http://localhost:8000/v1", "--questions", QUESTIONS, "--corpus", CORPUS,
            "--no-thinking", "--max-tool-calls-per-turn", "2", "--max-tokens", "2048", "--no-final-nudge",
        ]
    )  # fmt: skip
    monkeypatch.undo()
    summary = run_eval.main(**{**captured, "client": client, "out": str(tmp_path), "seeds": [0]})
    assert summary["config"]["thinking"] is False and summary["config"]["max_tool_calls_per_turn"] == 2
    assert summary["config"]["max_tokens"] == 2048 and summary["config"]["final_nudge"] is False
    assert client.requests
    for request in client.requests:
        assert request["chat_template_kwargs"] == {"enable_thinking": False} and request["max_tokens"] == 2048
