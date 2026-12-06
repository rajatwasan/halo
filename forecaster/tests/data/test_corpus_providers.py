"""Outgoing provider requests and conservative Firecrawl credit accounting."""

from datetime import date
from pathlib import Path
from unittest.mock import Mock

import pytest

from forecaster.data.corpus.firecrawl import CreditBudgetExceeded, FirecrawlProvider
from forecaster.data.corpus.gdelt import GdeltProvider
from forecaster.schema import Question, read_jsonl


@pytest.fixture
def question():
    return read_jsonl(Path(__file__).parents[1] / "fixtures/questions.jsonl", Question)[0]


def response(payload):
    result = Mock()
    result.status_code = 200
    result.json.return_value = payload
    return result


def search_result(url="https://news.example/story"):
    return {"success": True, "data": {"web": [{"url": url, "title": "Fed outlook"}]}, "creditsUsed": 2}


def scrape_result(published="2026-02-28T12:00:00Z"):
    return {
        "success": True,
        "data": {
            "markdown": "Policymakers debate their next move.",
            "metadata": {"publishedTime": published, "title": "Fed outlook"},
            "rawHtml": "<html></html>",
        },
    }


def test_gdelt_query_has_enddatetime_before_forecast_date(question):
    session = Mock()
    session.get.return_value = response({"articles": []})
    assert list(GdeltProvider(session=session).fetch(question, ["Fed rates"])) == []
    params = session.get.call_args.kwargs["params"]
    assert params["mode"] == "artlist"
    assert params["enddatetime"] == "20260228235959"
    assert params["startdatetime"] == "20251201000000"


def test_gdelt_extracts_and_date_guards(question, monkeypatch):
    listing = response(
        {
            "articles": [
                {"url": "https://news.example/before", "seendate": "20260228T120000Z", "title": "Before"},
                {"url": "https://news.example/after", "seendate": "20260301T120000Z", "title": "After"},
            ]
        }
    )
    article = response({})
    article.text = "<p>News text</p>"
    session = Mock()
    session.get.side_effect = [listing, article, article]
    monkeypatch.setattr("forecaster.data.corpus.gdelt.trafilatura.extract", lambda *a, **k: "News text")
    docs = list(GdeltProvider(session=session).fetch(question, ["Fed rates"]))
    assert [doc.title for doc in docs] == ["Before"]
    assert docs[0].published_date == date(2026, 2, 28)
    assert docs[0].provider == "gdelt"


def test_firecrawl_request_has_time_filter(question):
    session = Mock()
    session.post.side_effect = [response(search_result()), response(scrape_result())]
    provider = FirecrawlProvider("test-key", session=session)
    docs = list(provider.fetch(question, ["Fed rates"]))
    assert len(docs) == 1
    outgoing = session.post.call_args_list[0].kwargs["json"]
    assert outgoing["tbs"] == "cdr:1,cd_min:12/01/2025,cd_max:02/28/2026"
    assert session.post.call_args_list[1].kwargs["json"]["formats"] == ["markdown", "rawHtml"]
    assert provider.credits_used == 3


def test_firecrawl_credit_budget_stops(question):
    session = Mock()
    session.post.side_effect = [response(search_result()), response(scrape_result())]
    provider = FirecrawlProvider("test-key", credit_cap=3, session=session)
    iterator = provider.fetch(question, ["first", "second"])
    assert next(iterator).published_date == date(2026, 2, 28)
    with pytest.raises(CreditBudgetExceeded):
        next(iterator)
    assert session.post.call_count == 2
    assert provider.credits_used == 3
    assert provider.budget_exhausted


def test_firecrawl_undated_and_equal_cutoff_docs_dropped(question):
    session = Mock()
    session.post.side_effect = [
        response(search_result()),
        response(scrape_result("garbage")),
        response(search_result("https://news.example/other")),
        response(scrape_result("2026-03-01T00:00:00Z")),
    ]
    assert list(FirecrawlProvider("test-key", session=session).fetch(question, ["one", "two"])) == []


def test_firecrawl_keeps_reservation_when_reported_cost_is_lower(question):
    session = Mock()
    result = search_result()
    result["creditsUsed"] = 0
    session.post.side_effect = [response(result), response(scrape_result())]
    provider = FirecrawlProvider("test-key", credit_cap=3, session=session)
    assert len(list(provider.fetch(question, ["one"]))) == 1
    assert provider.credits_used == 3


def test_firecrawl_caps_scrapes_at_five_and_deduplicates(question):
    results = search_result()
    results["data"]["web"] = [{"url": f"https://news.example/{i}", "title": "News"} for i in range(8)]
    session = Mock()
    session.post.side_effect = [response(results), *[response(scrape_result()) for _ in range(5)], response(results)]
    docs = list(FirecrawlProvider("test-key", session=session).fetch(question, ["one", "two"]))
    assert len(docs) == 5
    assert session.post.call_count == 7


def test_firecrawl_no_request_when_cap_cannot_cover_search(question):
    session = Mock()
    provider = FirecrawlProvider("test-key", credit_cap=1, session=session)
    with pytest.raises(CreditBudgetExceeded):
        list(provider.fetch(question, ["one"]))
    session.post.assert_not_called()
    assert provider.credits_used == 0


def test_firecrawl_failed_request_stays_charged_and_error_hides_key(question):
    session = Mock()
    session.post.return_value = response({"success": False, "error": "test-key"})
    provider = FirecrawlProvider("test-key", session=session)
    with pytest.raises(RuntimeError) as error:
        list(provider.fetch(question, ["one"]))
    assert "test-key" not in str(error.value)
    assert provider.credits_used == 2


def test_firecrawl_from_env_validates_cap(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "test-key")
    monkeypatch.setenv("FIRECRAWL_CREDIT_CAP", "6001")
    with pytest.raises(ValueError, match="6000"):
        FirecrawlProvider.from_env()


def test_firecrawl_accounts_for_nested_scrape_credits_and_stops(question):
    session = Mock()
    scraped = scrape_result()
    scraped["data"]["metadata"]["creditsUsed"] = 2
    session.post.side_effect = [response(search_result()), response(scraped)]
    provider = FirecrawlProvider("test-key", credit_cap=4, session=session)
    iterator = provider.fetch(question, ["one", "two"])
    assert next(iterator).provider == "firecrawl"
    assert provider.credits_used == 4
    with pytest.raises(CreditBudgetExceeded):
        next(iterator)
    assert session.post.call_count == 2


def test_firecrawl_drops_post_cutoff_microdata_update(question):
    scraped = scrape_result()
    scraped["data"]["rawHtml"] = '<time itemprop="dateModified" datetime="2026-03-02T12:00:00Z">Updated</time>'
    session = Mock()
    session.post.side_effect = [response(search_result()), response(scraped)]
    assert list(FirecrawlProvider("test-key", session=session).fetch(question, ["one"])) == []


def rate_limited(retry_after=7):
    result = Mock()
    result.status_code = 429
    result.json.return_value = {"success": False, "error": "Rate limit exceeded", "retry_after_seconds": retry_after}
    result.headers = {"retry-after": str(retry_after)}
    return result


def test_firecrawl_waits_out_rate_limit_and_charges_once(question, monkeypatch):
    sleeps = []
    monkeypatch.setattr("forecaster.data.corpus.firecrawl.time.sleep", sleeps.append)
    session = Mock()
    session.post.side_effect = [response(search_result()), rate_limited(7), rate_limited(3), response(scrape_result())]
    provider = FirecrawlProvider("test-key", session=session)
    docs = list(provider.fetch(question, ["one"]))
    assert [d.url for d in docs] == ["https://news.example/story"]
    assert sleeps == [7, 3]
    assert provider.credits_used == 3


def test_firecrawl_gives_up_after_repeated_rate_limits(question, monkeypatch):
    monkeypatch.setattr("forecaster.data.corpus.firecrawl.time.sleep", lambda s: None)
    session = Mock()
    session.post.side_effect = [rate_limited()] * 10
    with pytest.raises(RuntimeError, match="HTTP 429"):
        list(FirecrawlProvider("test-key", session=session).fetch(question, ["one"]))
    assert session.post.call_count == 4


def refused(status):
    result = Mock()
    result.status_code = status
    result.json.return_value = {"success": False, "error": "This website is not supported"}
    return result


@pytest.mark.parametrize("status", [403, 404, 408, 500, 502])
def test_firecrawl_skips_a_page_it_cannot_scrape(question, status):
    session = Mock()
    two_hits = {
        "success": True,
        "data": {"web": [{"url": "https://blocked.example/a"}, {"url": "https://news.example/story"}]},
    }
    session.post.side_effect = [response(two_hits), refused(status), response(scrape_result())]
    provider = FirecrawlProvider("test-key", session=session)
    docs = list(provider.fetch(question, ["one"]))
    assert [d.url for d in docs] == ["https://news.example/story"]
    assert provider.credits_used == 4
    assert provider.pages_unavailable == 1


@pytest.mark.parametrize("status", [401, 402])
def test_firecrawl_account_errors_still_stop_the_scrape(question, status):
    session = Mock()
    session.post.side_effect = [response(search_result()), refused(status)]
    with pytest.raises(RuntimeError, match=f"HTTP {status}"):
        list(FirecrawlProvider("test-key", session=session).fetch(question, ["one"]))


def test_firecrawl_search_failure_still_stops(question):
    session = Mock()
    session.post.side_effect = [refused(500)]
    with pytest.raises(RuntimeError, match="HTTP 500"):
        list(FirecrawlProvider("test-key", session=session).fetch(question, ["one"]))


def test_gdelt_waits_out_a_rate_limit_then_reads_the_listing(question, monkeypatch):
    refused = Mock(status_code=429)
    listing = Mock(status_code=200)
    listing.json.return_value = {"articles": []}
    session = Mock()
    session.get.side_effect = [refused, listing]
    sleeps = []
    monkeypatch.setattr("forecaster.data.corpus.gdelt.time.sleep", sleeps.append)
    assert list(GdeltProvider(session=session).fetch(question, ["Fed rates"])) == []
    assert session.get.call_count == 2
    assert sleeps[1] > 5
