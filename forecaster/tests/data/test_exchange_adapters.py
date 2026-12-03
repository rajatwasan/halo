"""Exchange contracts using synthetic API shapes until live recordings are available."""

import copy
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from forecaster.data.questions import kalshi, polymarket
from forecaster.data.questions.records import sample_forecast_date

FIXTURES = Path(__file__).parents[1] / "fixtures" / "api"


@pytest.fixture(params=[polymarket, kalshi], ids=["polymarket", "kalshi"])
def exchange(request):
    data = json.loads((FIXTURES / f"{request.param.__name__.rsplit('.', 1)[-1]}_synthetic.json").read_text())
    return request.param, data


def test_polymarket_binary_resolved_parsed(monkeypatch):
    data = json.loads((FIXTURES / "polymarket_synthetic.json").read_text())
    monkeypatch.setattr(polymarket, "get_json", lambda *a, **kw: data["history"])
    question = polymarket.parse_market(data["market"])
    assert question.outcome == 1
    assert question.market_prob == 0.31
    assert question.source == "polymarket"
    assert question.resolve_date == date(2026, 6, 2)


@pytest.mark.parametrize("bad", ["multi", "cancelled", "annulled", "na"])
def test_exchange_non_binary_or_annulled_dropped(exchange, bad, monkeypatch):
    module, data = exchange
    market = copy.deepcopy(data["market"])
    if module is polymarket:
        if bad == "multi":
            market["outcomes"] = '["Alice", "Bob", "Carol"]'
        elif bad == "na":
            market["outcomePrices"] = '["0.5", "0.5"]'
        else:
            market["umaResolutionStatus"] = bad
    elif bad == "multi":
        market["market_type"] = "scalar"
    else:
        market["result"] = bad
    monkeypatch.setattr(module, "get_json", lambda *a, **kw: pytest.fail("Invalid market fetched history"))
    assert module.parse_market(market) is None


def test_exchange_market_prob_at_forecast_date(exchange, monkeypatch):
    module, data = exchange
    market = data["market"]
    market_id = f"polymarket:{market['id']}" if module is polymarket else f"kalshi:{market['ticker']}"
    forecast = sample_forecast_date(date(2026, 1, 1), date(2026, 6, 1), market_id)
    cutoff = datetime.combine(forecast, datetime.min.time(), tzinfo=UTC)
    before = int((cutoff - timedelta(seconds=1)).timestamp())
    at = int(cutoff.timestamp())
    history = (
        {"history": [{"t": before - 100, "p": 0.2}, {"t": at, "p": 1}, {"t": before, "p": 0.63}]}
        if module is polymarket
        else {
            "candlesticks": [
                {"end_period_ts": before - 100, "price": {"close": 20}},
                {"end_period_ts": at, "price": {"close": 100}},
                {"end_period_ts": before, "price": {"close": 63}},
            ]
        }
    )
    monkeypatch.setattr(module, "get_json", lambda *a, **kw: history)
    question = module.parse_market(market)
    assert question is not None
    assert question.market_prob == 0.63


def test_exchange_missing_resolution_date_dropped(exchange, monkeypatch):
    module, data = exchange
    market = data["market"]
    market.pop("closedTime" if module is polymarket else "settlement_ts")
    monkeypatch.setattr(module, "get_json", lambda *a, **kw: pytest.fail("Undated market fetched history"))
    assert module.parse_market(market) is None


def test_exchange_fetch_open_has_no_outcome(exchange, monkeypatch):
    module, data = exchange
    market = data["market"]
    market.pop("closedTime" if module is polymarket else "settlement_ts")
    if module is polymarket:
        market.update(closed=False, umaResolutionStatus="", outcomePrices='["0.4", "0.6"]')
        history = data["history"]
        pages = [[market]]
    else:
        market.update(status="open", result="")
        history = data["candlesticks"]
        pages = [{"markets": [market], "cursor": ""}]

    def get_json(url, params=None):
        if "prices-history" in url or "candlesticks" in url:
            return history
        return pages.pop(0) if pages else ([] if module is polymarket else {"markets": [], "cursor": ""})

    monkeypatch.setattr(module, "get_json", get_json)
    questions = module.fetch_open(date(2026, 6, 30))
    assert len(questions) == 1
    assert questions[0].outcome is None


def test_kalshi_cursor_pagination(monkeypatch):
    data = json.loads((FIXTURES / "kalshi_synthetic.json").read_text())
    pages = [
        {"markets": [data["market"]], "cursor": "next-page"},
        {"markets": [], "cursor": ""},
    ]
    seen = []

    def get_json(url, params=None):
        if "candlesticks" in url:
            return data["candlesticks"]
        seen.append(params.copy())
        return pages.pop(0) if pages else {"markets": [], "cursor": ""}

    monkeypatch.setattr(kalshi, "get_json", get_json)
    questions = kalshi.fetch_resolved(date(2026, 6, 1), date(2026, 6, 30))
    assert len(questions) == 1
    assert seen[1]["cursor"] == "next-page"


def test_kalshi_fetches_archive_and_fixed_point_prices(monkeypatch):
    data = json.loads((FIXTURES / "kalshi_synthetic.json").read_text())
    calls = []

    def get_json(url, params=None):
        calls.append(url)
        if "/historical/markets/" in url and url.endswith("candlesticks"):
            return {"candlesticks": [{"end_period_ts": 1767312000, "price": {"close": "0.3700"}}]}
        if url.endswith("/historical/markets"):
            return {"markets": [data["market"]], "cursor": ""}
        return {"markets": [], "cursor": ""}

    monkeypatch.setattr(kalshi, "get_json", get_json)
    questions = kalshi.fetch_resolved(date(2026, 6, 1), date(2026, 6, 30))
    assert len(questions) == 1
    assert questions[0].market_prob == 0.37
    assert any("/historical/markets/" in url and url.endswith("candlesticks") for url in calls)


def test_kalshi_event_category_and_yes_title(monkeypatch):
    data = json.loads((FIXTURES / "kalshi_synthetic.json").read_text())
    market = data["market"]
    market.pop("category")
    market.update(title="Example referendum", yes_sub_title="Passes with more than 60%")

    def get_json(url, params=None):
        if "/events/" in url:
            return {"event": {"category": "Politics", "title": "Example referendum"}}
        return data["candlesticks"]

    monkeypatch.setattr(kalshi, "get_json", get_json)
    question = kalshi.parse_market(market)
    assert question.category == "politics"
    assert "60%" in question.title


def test_polymarket_fetches_category_from_tags(monkeypatch):
    data = json.loads((FIXTURES / "polymarket_synthetic.json").read_text())
    market = data["market"]
    market.pop("category")

    def get_json(url, params=None):
        if url.endswith("/tags"):
            return [{"label": "Politics", "slug": "politics"}, {"label": "Elections", "slug": "elections"}]
        return data["history"]

    monkeypatch.setattr(polymarket, "get_json", get_json)
    assert polymarket.parse_market(market).category == "politics"
