"""Tavily request shape, date guard and credit ceiling."""

from datetime import date
from unittest.mock import Mock

import pytest

from forecaster.data.corpus.firecrawl import CreditBudgetExceeded
from forecaster.data.corpus.tavily import TavilyProvider
from forecaster.schema import Question


@pytest.fixture
def question():
    return Question(
        id="pm-1",
        source="polymarket",
        title="Will the Fed cut rates in March?",
        criteria="",
        open_date=date(2026, 1, 1),
        close_date=date(2026, 3, 18),
        resolve_date=date(2026, 3, 18),
        forecast_date=date(2026, 3, 1),
        outcome=0,
        market_prob=0.2,
        volume=1000.0,
        category="economy",
        dedupe_group="",
        split="train",
        play_money=False,
        url="https://polymarket.com/event/x",
    )


def _session(results):
    response = Mock(status_code=200)
    response.json.return_value = {"results": results}
    session = Mock()
    session.post.return_value = response
    return session


def test_tavily_request_ends_the_day_before_the_forecast_date(question):
    session = _session([])
    assert list(TavilyProvider("key", session=session).fetch(question, ["Fed rates"])) == []
    body = session.post.call_args.kwargs["json"]
    assert body["topic"] == "news"
    assert body["end_date"] == "2026-02-28"
    assert body["start_date"] == "2025-12-01"


def test_tavily_keeps_only_dated_pre_forecast_results(question):
    results = [
        {"url": "https://a.example/1", "published_date": "Fri, 20 Feb 2026 00:00:00 GMT", "raw_content": "Before."},
        {
            "url": "https://a.example/2",
            "published_date": "Sun, 01 Mar 2026 00:00:00 GMT",
            "raw_content": "On the day.",
        },
        {"url": "https://a.example/3", "published_date": None, "raw_content": "Undated."},
        {"url": "https://a.example/4", "published_date": "Fri, 20 Feb 2026 00:00:00 GMT", "raw_content": ""},
    ]
    docs = list(TavilyProvider("key", session=_session(results)).fetch(question, ["Fed rates"]))
    assert [doc.url for doc in docs] == ["https://a.example/1"]
    assert docs[0].published_date == date(2026, 2, 20)
    assert docs[0].provider == "tavily"


def test_tavily_credit_ceiling_stops_before_the_request(question):
    session = _session([])
    provider = TavilyProvider("key", credit_cap=1, session=session)
    with pytest.raises(CreditBudgetExceeded):
        list(provider.fetch(question, ["one", "two"]))
    assert session.post.call_count == 1
    assert provider.credits_used == 1


def test_tavily_http_error_is_loud(question):
    session = Mock()
    session.post.return_value = Mock(status_code=432)
    with pytest.raises(RuntimeError, match="HTTP 432"):
        list(TavilyProvider("key", session=session).fetch(question, ["Fed rates"]))
