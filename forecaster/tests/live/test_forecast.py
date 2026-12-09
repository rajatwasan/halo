import json
from datetime import UTC, date, datetime

import pytest

from forecaster.agent.loop import run_episode
from forecaster.live import eval_run, forecast
from forecaster.live.markets import polymarket_question
from forecaster.retrieval import CorpusIndex
from forecaster.schema import Doc, Question, Trajectory, read_jsonl, write_jsonl
from forecaster.tests.live.test_markets import POLY
from forecaster.tests.scripted_client import ScriptedClient, tool_call, turn

NOW = datetime(2026, 12, 3, 7, 15, 0, tzinfo=UTC)
TODAY = NOW.date()


def _doc(q: Question, name: str, published: date | None) -> Doc:
    return Doc(
        q.id, name, f"https://news.example/{name}", f"Fed {name}", published, f"Fed rates {name}.", "fed", "firecrawl"
    )


def _client(answers=(0.04,)):
    """Each seed searches once, then gives the next answer; ``None`` is an answer with no probability."""
    turns = []
    for p in answers:
        turns.append(turn(tool_calls=[tool_call("search", {"query": "fed rates"})]))
        turns.append(turn("No idea." if p is None else f"Unlikely.\n<probability>{p}</probability>"))
    return ScriptedClient(turns)


def test_forecast_question_freezes_snapshot_and_drops_todays_docs(tmp_path):
    q = polymarket_question(POLY, TODAY)
    docs = [_doc(q, "yesterday", date(2026, 12, 2)), _doc(q, "today", TODAY), _doc(q, "undated", None)]
    client = _client()
    (traj,) = forecast.forecast_question(q, POLY, docs, client, "m", seeds=[0], out=str(tmp_path), now=NOW)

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
        "seeds": [0],
        "probability": 0.04,
        "model_probability": 0.04,
        "blend_weight": None,
        "finishes": ["answer"],
        "n_docs": 1,
        "market_prob": 0.0005,
        "snapshot": "polymarket_3215005/20261203T071500Z",
    }


def test_forecast_question_appends_to_the_ledger(tmp_path):
    q = polymarket_question(POLY, TODAY)
    for minute in (0, 1):
        forecast.forecast_question(q, POLY, [], _client(), "m", [0], str(tmp_path), now=NOW.replace(minute=minute))
    assert len((tmp_path / "forecasts.jsonl").read_text().splitlines()) == 2


def test_main_wires_market_corpus_and_loop(tmp_path, monkeypatch):
    q = polymarket_question(POLY, TODAY)
    monkeypatch.setattr(forecast, "fetch_open_question", lambda url, today: (q, POLY))
    collected = []

    def collect(question, n_queries, max_docs):
        collected.append((question.forecast_date, n_queries, max_docs))
        return [_doc(question, "yesterday", date(2026, 12, 2))]

    (traj,) = forecast.main(
        question_url="https://polymarket.com/event/fed-decision",
        model="m",
        base_url="http://unused/v1",
        out=str(tmp_path),
        seeds=[0],
        client=_client(),
        collect=collect,
        now=NOW,
    )
    assert collected == [(TODAY, forecast.DEFAULT_QUERIES, forecast.DEFAULT_MAX_DOCS)]
    assert traj.probability == 0.04
    assert (tmp_path / "forecasts.jsonl").exists()


def test_forecast_question_refuses_a_taken_snapshot_before_running(tmp_path):
    q = polymarket_question(POLY, TODAY)
    forecast.forecast_question(q, POLY, [], _client(), "m", [0], str(tmp_path), now=NOW)
    client = _client()
    with pytest.raises(FileExistsError):
        forecast.forecast_question(q, POLY, [], client, "m", [0], str(tmp_path), now=NOW)
    assert client.requests == []


def _ledger(tmp_path):
    (record,) = [json.loads(line) for line in (tmp_path / "forecasts.jsonl").read_text().splitlines()]
    return record


def test_forecast_question_averages_seeds_and_blends_with_the_market(tmp_path):
    q = polymarket_question(POLY, TODAY)
    trajs = forecast.forecast_question(
        q, POLY, [], _client([0.2, None, 0.6]), "m", [0, 1, 2], str(tmp_path), now=NOW, blend_weight=0.25
    )
    assert [t.seed for t in trajs] == [0, 1, 2]
    assert [t.probability for t in trajs] == [0.2, None, 0.6]
    record = _ledger(tmp_path)
    # The seed without an answer is left out of the mean; the market price is 0.0005.
    assert record["model_probability"] == pytest.approx(0.4)
    assert record["probability"] == pytest.approx(0.25 * 0.4 + 0.75 * 0.0005)
    assert record["seeds"] == [0, 1, 2] and record["blend_weight"] == 0.25
    assert record["finishes"][0] == record["finishes"][2] == "answer" and record["finishes"][1] != "answer"
    snap = tmp_path / "polymarket_3215005" / "20261203T071500Z"
    assert len(read_jsonl(snap / "trajectory.jsonl", Trajectory)) == 3


def test_forecast_question_falls_back_to_the_market_only_when_blending(tmp_path):
    q = polymarket_question(POLY, TODAY)
    forecast.forecast_question(q, POLY, [], _client([None]), "m", [0], str(tmp_path / "blend"), NOW, blend_weight=0.25)
    assert _ledger(tmp_path / "blend")["probability"] == 0.0005
    forecast.forecast_question(q, POLY, [], _client([None]), "m", [0], str(tmp_path / "alone"), NOW)
    assert _ledger(tmp_path / "alone")["probability"] is None


def test_forecast_question_refuses_no_seeds_before_claiming_a_snapshot(tmp_path):
    q = polymarket_question(POLY, TODAY)
    with pytest.raises(ValueError, match="seed"):
        forecast.forecast_question(q, POLY, [], _client(), "m", [], str(tmp_path), now=NOW)
    assert list(tmp_path.iterdir()) == []


def test_eval_run_freezes_one_forecast_per_market_from_job_trajectories(tmp_path):
    q = polymarket_question(POLY, TODAY)
    index = CorpusIndex([], cutoff=q.forecast_date)
    run = tmp_path / "run"
    run.mkdir()
    for seed, p in enumerate([0.2, 0.6]):
        write_jsonl(run / f"trajectories_seed{seed}.jsonl", [run_episode(_client([p]), "served", q, index, seed)])
    write_jsonl(tmp_path / "questions.jsonl", [q])
    write_jsonl(tmp_path / "corpus.jsonl", [_doc(q, "old", date(2026, 11, 1))])
    markets = tmp_path / "markets.json"
    markets.write_text(json.dumps({"forecast_time": NOW.isoformat(), "markets": {q.id: POLY}}))
    args = [str(run), str(tmp_path / "questions.jsonl"), str(tmp_path / "corpus.jsonl"), str(markets)]

    (record,) = eval_run.main(*args, model="rl", out=str(tmp_path / "fresh"), blend_weight=0.5)

    assert record == _ledger(tmp_path / "fresh")
    assert record["model"] == "rl" and record["seeds"] == [0, 1] and record["n_docs"] == 1
    assert record["model_probability"] == pytest.approx(0.4)
    assert record["probability"] == pytest.approx(0.5 * 0.4 + 0.5 * 0.0005)
    assert record["forecast_time"] == NOW.isoformat()
    snap = tmp_path / "fresh" / record["snapshot"]
    assert len(read_jsonl(snap / "trajectory.jsonl", Trajectory)) == 2
    assert json.loads((snap / "market.json").read_text()) == POLY


def test_eval_run_refuses_a_market_the_run_never_played(tmp_path):
    q = polymarket_question(POLY, TODAY)
    run = tmp_path / "run"
    run.mkdir()
    write_jsonl(run / "trajectories_seed0.jsonl", [])
    write_jsonl(tmp_path / "questions.jsonl", [q])
    write_jsonl(tmp_path / "corpus.jsonl", [])
    markets = tmp_path / "markets.json"
    markets.write_text(json.dumps({"forecast_time": NOW.isoformat(), "markets": {q.id: POLY}}))
    with pytest.raises(ValueError, match=q.id):
        eval_run.main(
            str(run), str(tmp_path / "questions.jsonl"), str(tmp_path / "corpus.jsonl"), str(markets), "rl",
            str(tmp_path / "fresh"),
        )  # fmt: skip
    assert not (tmp_path / "fresh").exists()
