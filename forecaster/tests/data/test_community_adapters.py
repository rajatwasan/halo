"""Community adapter regressions using explicitly synthetic API-shaped fixtures."""

import copy
import json
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.error import HTTPError

import pytest

from forecaster.data.questions import manifold, metaculus
from forecaster.data.questions.records import sample_forecast_date

FIXTURES = Path(__file__).parents[1] / "fixtures" / "api"


def load_fixture(source):
    return json.loads((FIXTURES / f"{source}_synthetic.json").read_text())


def test_manifold_binary_resolved_parsed(monkeypatch):
    fixture = load_fixture("manifold")
    calls = []

    def get_json(url, params=None):
        calls.append((url, params))
        if url.endswith("/search-markets"):
            return [fixture["market"]] if params["offset"] == 0 else []
        if url.endswith("/bets"):
            return fixture["bets"]
        return fixture["market"]

    monkeypatch.setattr(manifold, "get_json", get_json)
    rows = manifold.fetch_resolved(date(2025, 6, 1), date(2025, 8, 1))
    assert len(rows) == 1
    q = rows[0]
    assert q.outcome == 1 and q.play_money is True
    assert q.id == "manifold:manifold-clean"
    cutoff = datetime.combine(q.forecast_date, datetime.min.time(), UTC).timestamp() * 1000
    before = [bet for bet in fixture["bets"] if bet["createdTime"] < cutoff]
    expected = max(before, key=lambda bet: bet["createdTime"])["probAfter"]
    assert q.market_prob == expected
    assert q.market_prob != 1
    assert any(url.endswith("/market/manifold-clean") for url, _ in calls)


def test_metaculus_binary_resolved_parsed(monkeypatch):
    fixture = load_fixture("metaculus")

    def get_json(url, params=None):
        if url.endswith("/posts/"):
            return {"results": [fixture["post"]], "next": None}
        return fixture["post"]

    monkeypatch.setattr(metaculus, "get_json", get_json)
    rows = metaculus.fetch_resolved(date(2025, 6, 1), date(2025, 8, 1))
    assert len(rows) == 1
    assert rows[0].outcome == 1 and rows[0].play_money is False
    assert rows[0].id == "metaculus:123"
    assert rows[0].volume == 100
    assert rows[0].market_prob in (0.4, 0.62)


@pytest.mark.parametrize("resolution", ["N/A", "MKT", "CANCEL", "annulled", None])
def test_manifold_non_binary_or_annulled_dropped(monkeypatch, resolution):
    fixture = load_fixture("manifold")
    fixture["market"]["resolution"] = resolution
    monkeypatch.setattr(manifold, "get_json", lambda url, params=None: [fixture["market"]])
    assert manifold.fetch_resolved(date(2025, 6, 1), date(2025, 8, 1)) == []


@pytest.mark.parametrize("resolution", ["annulled", "ambiguous", -2, -1, 0.5, None])
def test_metaculus_non_binary_or_annulled_dropped(monkeypatch, resolution):
    fixture = load_fixture("metaculus")
    fixture["post"]["question"]["resolution"] = resolution
    monkeypatch.setattr(metaculus, "get_json", lambda url, params=None: {"results": [fixture["post"]], "next": None})
    assert metaculus.fetch_resolved(date(2025, 6, 1), date(2025, 8, 1)) == []


@pytest.mark.parametrize("source", [manifold, metaculus])
def test_community_multi_outcome_dropped(monkeypatch, source):
    if source is manifold:
        fixture = load_fixture("manifold")["market"]
        fixture["outcomeType"] = "MULTIPLE_CHOICE"
        response = [fixture]
    else:
        fixture = load_fixture("metaculus")["post"]
        fixture["question"]["type"] = "multiple_choice"
        response = {"results": [fixture], "next": None}
    monkeypatch.setattr(source, "get_json", lambda url, params=None: response)
    assert source.fetch_resolved(date(2025, 6, 1), date(2025, 8, 1)) == []


@pytest.mark.parametrize("status", [401, 403])
def test_metaculus_auth_unavailable_logged_and_skipped(monkeypatch, caplog, status):
    def unauthorized(url, params=None):
        raise HTTPError(url, status, "auth required", {}, None)

    monkeypatch.setattr(metaculus, "get_json", unauthorized)
    assert metaculus.fetch_resolved(date(2025, 6, 1), date(2025, 8, 1)) == []
    assert "authentication" in caplog.text.lower()


def test_manifold_bets_paginated_without_current_price_fallback(monkeypatch):
    fixture = load_fixture("manifold")
    cutoff = sample_forecast_date(date(2025, 6, 1), date(2025, 7, 1), "manifold:manifold-clean")
    cutoff_ms = datetime.combine(cutoff, datetime.min.time(), UTC).timestamp() * 1000
    recent = [{"id": f"recent-{i}", "createdTime": cutoff_ms + i + 1, "probAfter": 0.99} for i in range(1000)]
    old = [{"id": "old", "createdTime": cutoff_ms - 1, "probAfter": 0.45}]
    cursors = []

    def get_json(url, params=None):
        if url.endswith("/search-markets"):
            return [fixture["market"]] if params["offset"] == 0 else []
        if url.endswith("/bets"):
            cursors.append(params.get("before"))
            return old if params.get("before") else recent
        return fixture["market"]

    monkeypatch.setattr(manifold, "get_json", get_json)
    rows = manifold.fetch_resolved(date(2025, 6, 1), date(2025, 8, 1))
    assert len(rows) == 1 and rows[0].market_prob == 0.45
    assert cursors == [None, "recent-999"]


def test_metaculus_pagination(monkeypatch):
    post = load_fixture("metaculus")["post"]
    offsets = []

    def get_json(url, params=None):
        if url.endswith("/posts/"):
            offsets.append(params["offset"])
            if params["offset"] == 0:
                return {"results": [], "next": "https://www.metaculus.com/api/posts/?offset=100"}
            return {"results": [post], "next": None}
        return post

    monkeypatch.setattr(metaculus, "get_json", get_json)
    assert len(metaculus.fetch_resolved(date(2025, 6, 1), date(2025, 8, 1))) == 1
    assert offsets == [0, 100]


@pytest.mark.parametrize("source", [manifold, metaculus])
def test_community_open_markets_have_no_outcome(monkeypatch, source):
    if source is manifold:
        fixture = load_fixture("manifold")
        fixture["market"]["isResolved"] = False
        fixture["market"].pop("resolution")
        fixture["market"]["closeTime"] = 1797465600000
        fixture["market"]["createdTime"] = 1785542400000
        fixture["bets"] = [{"id": "early", "createdTime": 1785628800000, "probAfter": 0.4}]

        def get_json(url, params=None):
            if url.endswith("/search-markets"):
                return [fixture["market"]] if params["offset"] == 0 else []
            return fixture["bets"] if url.endswith("/bets") else fixture["market"]
    else:
        post = copy.deepcopy(load_fixture("metaculus")["post"])
        post["question"]["resolution"] = None
        post["question"]["open_time"] = "2026-08-01T00:00:00Z"
        post["question"]["scheduled_close_time"] = "2026-12-17T00:00:00Z"
        post["question"]["scheduled_resolve_time"] = "2026-12-17T00:00:00Z"
        post["question"]["actual_resolve_time"] = None
        post["question"]["aggregations"]["recency_weighted"]["history"] = [
            {"start_time": 1785628800, "centers": [0.4]}
        ]

        def get_json(url, params=None):
            return {"results": [post], "next": None} if url.endswith("/posts/") else post

    monkeypatch.setattr(source, "get_json", get_json)
    rows = source.fetch_open(date(2026, 12, 17))
    assert len(rows) == 1 and rows[0].outcome is None
    assert rows[0].resolve_date == date(2026, 12, 17)


def test_manifold_cash_market_excluded(monkeypatch):
    market = load_fixture("manifold")["market"]
    market["token"] = "CASH"
    monkeypatch.setattr(manifold, "get_json", lambda url, params=None: [market])
    assert manifold.fetch_resolved(date(2025, 6, 1), date(2025, 8, 1)) == []


def test_metaculus_repeated_page_fails_instead_of_looping(monkeypatch):
    post = load_fixture("metaculus")["post"]
    calls = []

    def get_json(url, params=None):
        calls.append(url)
        if len(calls) > 3:
            raise RuntimeError("pagination loop")
        return {"results": [post], "next": "https://www.metaculus.com/api/posts/?offset=100"}

    monkeypatch.setattr(metaculus, "get_json", get_json)
    with pytest.raises(ValueError, match="pagination did not advance"):
        metaculus.fetch_resolved(date(2025, 6, 1), date(2025, 8, 1))


def test_metaculus_closed_unresolved_not_fresh(monkeypatch):
    post = load_fixture("metaculus")["post"]
    post["question"]["resolution"] = None
    post["question"]["scheduled_resolve_time"] = "2026-12-17T00:00:00Z"
    monkeypatch.setattr(metaculus, "get_json", lambda url, params=None: {"results": [post], "next": None})
    assert metaculus.fetch_open(date(2026, 12, 17)) == []


def test_metaculus_withheld_resolutions_skip_the_source(monkeypatch, caplog):
    post = copy.deepcopy(load_fixture("metaculus")["post"])
    post["question"]["resolution"] = None
    monkeypatch.setattr(metaculus, "get_json", lambda url, params=None: {"results": [post], "next": "more"})
    assert metaculus.fetch_resolved(date(2025, 6, 1), date(2025, 8, 1)) == []
    assert "withheld" in caplog.text


def test_manifold_volume_floor_skips_detail_requests(monkeypatch):
    market = copy.deepcopy(load_fixture("manifold")["market"])

    def get_json(url, params=None):
        if "search-markets" in url:
            return [market]
        pytest.fail("Low-volume market fetched detail")

    monkeypatch.setattr(manifold, "get_json", get_json)
    assert manifold.fetch_resolved(date(2025, 6, 1), date(2025, 8, 1), min_volume=1e12) == []
