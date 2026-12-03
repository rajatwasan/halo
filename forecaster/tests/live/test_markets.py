import json
from datetime import date

import pytest

from forecaster.live import markets
from forecaster.live.markets import fetch_open_question, kalshi_question, polymarket_question, resolve_market_ref

TODAY = date(2026, 12, 3)

POLY = {
    "id": "3215005",
    "slug": "fed-50-bps-december",
    "question": "Will the Fed decrease interest rates by 50+ bps after the December 2026 meeting?",
    "description": "Resolves to the FOMC statement for December 8-9, 2026.",
    "startDate": "2026-07-30T00:53:15.730668Z",
    "endDate": "2026-12-09T23:59:00Z",
    "closed": False,
    "active": True,
    "outcomes": '["Yes", "No"]',
    "outcomePrices": '["0.0005", "0.9995"]',
    "umaResolutionStatus": None,
    "volumeNum": 12837392.5,
    "category": None,
}

KALSHI = {
    "ticker": "KXFEDDECISION-26DEC-H0",
    "event_ticker": "KXFEDDECISION-26DEC",
    "market_type": "binary",
    "status": "active",
    "result": "",
    "title": "Will the Fed hold rates in December 2026?",
    "yes_sub_title": "Hold",
    "rules_primary": "Resolves Yes if the upper bound is unchanged.",
    "rules_secondary": "Source: FOMC statement.",
    "open_time": "2026-10-01T14:00:00Z",
    "close_time": "2026-12-09T18:55:00Z",
    "expected_expiration_time": "2026-12-09T19:00:00Z",
    "last_price_dollars": "0.9100",
    "volume_fp": "120345.00",
    "category": "Economics",
}


def test_resolve_market_ref():
    assert resolve_market_ref("https://polymarket.com/event/fed-decision/fed-50-bps-december") == (
        "polymarket",
        "fed-50-bps-december",
    )
    assert resolve_market_ref("https://polymarket.com/event/fed-decision?tid=1") == ("polymarket", "fed-decision")
    assert resolve_market_ref("https://kalshi.com/markets/kxfeddecision/fed-decision/kxfeddecision-26dec-h0") == (
        "kalshi",
        "KXFEDDECISION-26DEC-H0",
    )
    with pytest.raises(ValueError, match="Polymarket or Kalshi"):
        resolve_market_ref("https://manifold.markets/x/y")


def test_polymarket_question_is_dated_today_and_hides_nothing_needed():
    q = polymarket_question(POLY, TODAY)
    assert q.id == "polymarket:3215005" and q.source == "polymarket" and q.split == "fresh"
    assert (q.open_date, q.close_date, q.resolve_date, q.forecast_date) == (
        date(2026, 7, 30),
        date(2026, 12, 9),
        date(2026, 12, 9),
        TODAY,
    )
    assert q.outcome is None and q.market_prob == pytest.approx(0.0005)
    assert q.criteria == POLY["description"] and q.url == "https://polymarket.com/market/fed-50-bps-december"


def test_kalshi_question():
    q = kalshi_question(KALSHI, TODAY)
    assert q.id == "kalshi:KXFEDDECISION-26DEC-H0" and q.forecast_date == TODAY and q.outcome is None
    assert q.title == "Will the Fed hold rates in December 2026?"
    assert "unchanged" in q.criteria and "FOMC statement" in q.criteria
    assert q.market_prob == pytest.approx(0.91) and q.category == "economics"


@pytest.mark.parametrize(
    "change",
    [
        {"outcomes": '["Trump", "Harris"]'},
        {"closed": True},
        {"umaResolutionStatus": "resolved"},
        {"endDate": "2026-12-02T23:00:00Z"},
        {"endDate": None},
    ],
)
def test_polymarket_rejects_non_binary_closed_or_past(change):
    with pytest.raises(ValueError):
        polymarket_question(POLY | change, TODAY)


@pytest.mark.parametrize(
    "change",
    [{"market_type": "scalar"}, {"status": "settled"}, {"result": "yes"}, {"close_time": "2026-12-01T00:00:00Z"}],
)
def test_kalshi_rejects_non_binary_settled_or_past(change):
    with pytest.raises(ValueError):
        kalshi_question(KALSHI | change, TODAY)


def test_fetch_open_question_from_polymarket_event_with_one_market(monkeypatch):
    calls = []

    def fake_get(url, params):
        calls.append((url, params))
        if url.endswith("/markets"):
            return []
        return [{"slug": "fed-decision", "markets": [POLY]}]

    monkeypatch.setattr(markets, "_get_json", fake_get)
    q, raw = fetch_open_question("https://polymarket.com/event/fed-decision", TODAY)
    assert q.id == "polymarket:3215005" and raw == POLY
    assert calls == [(markets.POLYMARKET_API + "/markets", {"slug": "fed-decision"}),
                     (markets.POLYMARKET_API + "/events", {"slug": "fed-decision"})]  # fmt: skip


def test_fetch_open_question_refuses_ambiguous_event(monkeypatch):
    other = POLY | {"slug": "fed-25-bps-december", "id": "2"}
    monkeypatch.setattr(
        markets, "_get_json", lambda url, params: [] if url.endswith("/markets") else [{"markets": [POLY, other]}]
    )
    with pytest.raises(ValueError, match="fed-25-bps-december"):
        fetch_open_question("https://polymarket.com/event/fed-decision", TODAY)


def test_fetch_open_question_from_kalshi_event_ticker(monkeypatch):
    def fake_get(url, params=None):
        if "/markets/" in url:
            raise markets.NotFound(url)
        return {"event": {"category": "Economics"}, "markets": [KALSHI | {"category": None}]}

    monkeypatch.setattr(markets, "_get_json", fake_get)
    q, raw = fetch_open_question("https://kalshi.com/markets/kxfeddecision/x/kxfeddecision-26dec", TODAY)
    assert q.id == "kalshi:KXFEDDECISION-26DEC-H0" and q.category == "economics"
    assert json.dumps(raw)


def test_fetch_open_question_ignores_closed_markets_of_an_event(monkeypatch):
    closed = POLY | {"slug": "fed-25-bps-december", "id": "2", "closed": True}
    monkeypatch.setattr(
        markets, "_get_json", lambda url, params: [] if url.endswith("/markets") else [{"markets": [closed, POLY]}]
    )
    q, _ = fetch_open_question("https://polymarket.com/event/fed-decision", TODAY)
    assert q.id == "polymarket:3215005"


def test_market_parsing_tolerates_missing_title_and_parsed_lists():
    assert kalshi_question(KALSHI | {"title": None}, TODAY).title == "Hold"
    assert (
        polymarket_question(POLY | {"outcomes": ["Yes", "No"], "outcomePrices": ["0.2", "0.8"]}, TODAY).market_prob
        == 0.2
    )
