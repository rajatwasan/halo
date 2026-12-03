import json
from datetime import UTC, date, datetime

import pytest

from forecaster.live import forecast
from forecaster.live.markets import polymarket_question
from forecaster.schema import Doc, Question, Trajectory, read_jsonl
from forecaster.tests.live.test_markets import POLY
from forecaster.tests.scripted_client import ScriptedClient, tool_call, turn

NOW = datetime(2026, 12, 3, 7, 15, 0, tzinfo=UTC)
TODAY = NOW.date()


def _doc(q: Question, name: str, published: date | None) -> Doc:
    return Doc(
        q.id, name, f"https://news.example/{name}", f"Fed {name}", published, f"Fed rates {name}.", "fed", "firecrawl"
    )


def _client():
    return ScriptedClient(
        [
            turn(tool_calls=[tool_call("search", {"query": "fed rates"})]),
            turn("Unlikely.\n<probability>0.04</probability>"),
        ]
    )


def test_forecast_question_freezes_snapshot_and_drops_todays_docs(tmp_path):
    q = polymarket_question(POLY, TODAY)
    docs = [_doc(q, "yesterday", date(2026, 12, 2)), _doc(q, "today", TODAY), _doc(q, "undated", None)]
    client = _client()
    traj = forecast.forecast_question(q, POLY, docs, client, "m", seed=0, out=str(tmp_path), now=NOW)

    assert traj.probability == 0.04 and traj.finish == "answer" and traj.outcome is None
    sent = json.dumps([r["messages"] for r in client.requests])
    assert "news.example/yesterday" in sent and "news.example/today" not in sent and "undated" not in sent

    snap = tmp_path / "polymarket_3215005" / "20261203T071500Z"
    assert read_jsonl(snap / "question.jsonl", Question) == [q]
    assert read_jsonl(snap / "corpus.jsonl", Doc) == docs
    assert read_jsonl(snap / "trajectory.jsonl", Trajectory)[0].probability == 0.04
    assert json.loads((snap / "market.json").read_text()) == POLY
    (record,) = [json.loads(line) for line in (tmp_path / "forecasts.jsonl").read_text().splitlines()]
    assert record == {
        "question_id": "polymarket:3215005",
        "url": q.url,
        "title": q.title,
        "forecast_date": "2026-12-03",
        "forecast_time": "2026-12-03T07:15:00+00:00",
        "close_date": "2026-12-09",
        "model": "m",
        "seed": 0,
        "probability": 0.04,
        "finish": "answer",
        "n_docs": 1,
        "market_prob": 0.0005,
        "snapshot": "polymarket_3215005/20261203T071500Z",
    }


def test_forecast_question_appends_to_the_ledger(tmp_path):
    q = polymarket_question(POLY, TODAY)
    for minute in (0, 1):
        forecast.forecast_question(q, POLY, [], _client(), "m", 0, str(tmp_path), now=NOW.replace(minute=minute))
    assert len((tmp_path / "forecasts.jsonl").read_text().splitlines()) == 2


def test_main_wires_market_corpus_and_loop(tmp_path, monkeypatch):
    q = polymarket_question(POLY, TODAY)
    monkeypatch.setattr(forecast, "fetch_open_question", lambda url, today: (q, POLY))
    collected = []

    def collect(question, n_queries, max_docs):
        collected.append((question.forecast_date, n_queries, max_docs))
        return [_doc(question, "yesterday", date(2026, 12, 2))]

    traj = forecast.main(
        question_url="https://polymarket.com/event/fed-decision",
        model="m",
        base_url="http://unused/v1",
        out=str(tmp_path),
        client=_client(),
        collect=collect,
        now=NOW,
    )
    assert collected == [(TODAY, forecast.DEFAULT_QUERIES, forecast.DEFAULT_MAX_DOCS)]
    assert traj.probability == 0.04
    assert (tmp_path / "forecasts.jsonl").exists()


def test_forecast_question_refuses_a_taken_snapshot_before_running(tmp_path):
    q = polymarket_question(POLY, TODAY)
    forecast.forecast_question(q, POLY, [], _client(), "m", 0, str(tmp_path), now=NOW)
    client = _client()
    with pytest.raises(FileExistsError):
        forecast.forecast_question(q, POLY, [], client, "m", 0, str(tmp_path), now=NOW)
    assert client.requests == []
