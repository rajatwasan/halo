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
        listing = {"markets": [market], "next_cursor": None}
    else:
        market.update(status="open", result="")
        history = data["candlesticks"]
        listing = {"events": [{"category": "Politics", "markets": [market]}], "cursor": ""}

    def get_json(url, params=None):
        if "prices-history" in url or "candlesticks" in url:
            return history
        if url.endswith("/historical/cutoff"):
            return {"market_settled_ts": "2026-01-01T00:00:00Z"}
        return listing

    monkeypatch.setattr(module, "get_json", get_json)
    questions = module.fetch_open(date(2026, 6, 30))
    assert len(questions) == 1
    assert questions[0].outcome is None


def _kalshi_listing(data, pages, seen=None):
    def get_json(url, params=None):
        if "candlesticks" in url:
            return data["candlesticks"]
        if url.endswith("/historical/cutoff"):
            return {"market_settled_ts": "2026-01-01T00:00:00Z"}
        if seen is not None:
            seen.append(params.copy())
        return pages.pop(0) if pages else {"events": [], "cursor": ""}

    return get_json


def test_kalshi_cursor_pagination(monkeypatch):
    data = json.loads((FIXTURES / "kalshi_synthetic.json").read_text())
    pages = [
        {"events": [{"category": "Politics", "markets": [data["market"]]}], "cursor": "next-page"},
        {"events": [], "cursor": ""},
    ]
    seen = []
    monkeypatch.setattr(kalshi, "get_json", _kalshi_listing(data, pages, seen))
    questions = kalshi.fetch_resolved(date(2026, 6, 1), date(2026, 6, 30))
    assert len(questions) == 1
    assert seen[0]["with_nested_markets"] == "true"
    assert seen[1]["cursor"] == "next-page"


def test_kalshi_volume_floor_skips_history(monkeypatch):
    data = json.loads((FIXTURES / "kalshi_synthetic.json").read_text())
    pages = [{"events": [{"category": "Politics", "markets": [data["market"]]}], "cursor": ""}]
    monkeypatch.setattr(kalshi, "get_json", _kalshi_listing(data, pages))
    assert kalshi.fetch_resolved(date(2026, 6, 1), date(2026, 6, 30), min_volume=1e12) == []


def test_kalshi_archived_settlement_uses_historical_candles(monkeypatch):
    data = json.loads((FIXTURES / "kalshi_synthetic.json").read_text())
    calls = []

    def get_json(url, params=None):
        calls.append(url)
        if "/historical/markets/" in url and url.endswith("candlesticks"):
            return {"candlesticks": [{"end_period_ts": 1767312000, "price": {"close": "0.3700"}}]}
        if url.endswith("/historical/cutoff"):
            return {"market_settled_ts": "2030-01-01T00:00:00Z"}
        if url.endswith("/events"):
            return {"events": [{"category": "Politics", "markets": [data["market"]]}], "cursor": ""}
        return {"candlesticks": []}

    monkeypatch.setattr(kalshi, "get_json", get_json)
    questions = kalshi.fetch_resolved(date(2026, 6, 1), date(2026, 6, 30))
    assert len(questions) == 1
    assert questions[0].market_prob == 0.37
    assert not any("/series/" in url for url in calls)


@pytest.mark.parametrize(
    ("candle", "expected"),
    [
        ({"price": {"close_dollars": "0.4100"}}, 0.41),
        ({"price": {"previous_dollars": "0.9800"}}, 0.98),
        ({"price": {}, "yes_bid": {"close_dollars": "0.20"}, "yes_ask": {"close_dollars": "0.30"}}, 0.25),
    ],
)
def test_kalshi_candle_without_trades_keeps_a_price(monkeypatch, candle, expected):
    data = json.loads((FIXTURES / "kalshi_synthetic.json").read_text())
    monkeypatch.setattr(
        kalshi, "get_json", lambda *a, **kw: {"candlesticks": [{"end_period_ts": 1767312000, **candle}]}
    )
    assert kalshi.parse_market(data["market"]).market_prob == pytest.approx(expected)


def test_kalshi_event_category_and_yes_title(monkeypatch):
    data = json.loads((FIXTURES / "kalshi_synthetic.json").read_text())
    market = data["market"]
    market.pop("category")
    market.update(title="Example referendum", yes_sub_title="Passes with more than 60%")
    monkeypatch.setattr(kalshi, "get_json", lambda *a, **kw: data["candlesticks"])
    question = kalshi.parse_market(market, event={"category": "Politics", "title": "Example referendum"})
    assert question.category == "politics"
    assert "60%" in question.title


def test_polymarket_category_from_inline_tags(monkeypatch):
    data = json.loads((FIXTURES / "polymarket_synthetic.json").read_text())
    market = data["market"]
    market.pop("category")
    market["tags"] = [{"label": "Politics", "slug": "politics"}, {"label": "Elections", "slug": "elections"}]
    monkeypatch.setattr(polymarket, "get_json", lambda *a, **kw: data["history"])
    assert polymarket.parse_market(market).category == "politics elections"


def test_polymarket_early_resolution_ends_the_forecast_window(monkeypatch):
    data = json.loads((FIXTURES / "polymarket_synthetic.json").read_text())
    market = data["market"]
    market["endDate"] = "2026-12-31T00:00:00Z"
    monkeypatch.setattr(polymarket, "get_json", lambda *a, **kw: data["history"])
    question = polymarket.parse_market(market)
    assert question.close_date == question.resolve_date == date(2026, 6, 2)
    assert question.forecast_date < question.resolve_date
    assert question.scheduled_close_date == date(2026, 12, 31)


def test_polymarket_history_window_fits_the_clob_limit(monkeypatch):
    data = json.loads((FIXTURES / "polymarket_synthetic.json").read_text())
    seen = []

    def get_json(url, params=None):
        seen.append(params)
        return data["history"]

    monkeypatch.setattr(polymarket, "get_json", get_json)
    polymarket.parse_market(data["market"])
    assert 0 < seen[0]["endTs"] - seen[0]["startTs"] <= polymarket.HISTORY_WINDOW.total_seconds()


def test_polymarket_keyset_pagination(monkeypatch):
    data = json.loads((FIXTURES / "polymarket_synthetic.json").read_text())
    pages = [{"markets": [data["market"]], "next_cursor": "abc"}, {"markets": [], "next_cursor": None}]
    seen = []

    def get_json(url, params=None):
        if "prices-history" in url:
            return data["history"]
        seen.append(params.copy())
        return pages.pop(0)

    monkeypatch.setattr(polymarket, "get_json", get_json)
    questions = polymarket.fetch_resolved(date(2026, 6, 1), date(2026, 6, 30), min_volume=500)
    assert len(questions) == 1
    assert seen[0]["volume_num_min"] == 500
    assert seen[1]["after_cursor"] == "abc"
