"""Date-bounded Tavily news search with a per-run credit ceiling."""

import hashlib
import os
from collections.abc import Iterator
from datetime import timedelta

import requests

from forecaster.data.corpus.dates import parse_published
from forecaster.data.corpus.firecrawl import CreditBudgetExceeded
from forecaster.schema import Doc, Question

SEARCH_URL = "https://api.tavily.com/search"
RESULTS_PER_QUERY = 10


class TavilyProvider:
    def __init__(self, api_key: str, credit_cap: int = 500, session=None):
        if not api_key:
            raise ValueError("Set TAVILY_API_KEY before building Tavily corpora")
        if type(credit_cap) is not int or not 0 <= credit_cap <= 1000:
            raise ValueError("TAVILY_CREDIT_CAP must be an integer between 0 and 1000")
        self.credit_cap = credit_cap
        self.credits_used = 0
        self.budget_exhausted = False
        self.session = session if session is not None else requests.Session()
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    @classmethod
    def from_env(cls):
        try:
            credit_cap = int(os.environ.get("TAVILY_CREDIT_CAP", "500"))
        except ValueError:
            raise ValueError("TAVILY_CREDIT_CAP must be an integer between 0 and 1000") from None
        return cls(os.environ.get("TAVILY_API_KEY", ""), credit_cap=credit_cap)

    def fetch(self, question: Question, queries: list[str], max_docs: int = 30) -> Iterator[Doc]:
        if max_docs <= 0:
            return
        start = question.forecast_date - timedelta(days=90)
        end = question.forecast_date - timedelta(days=1)
        seen = set()
        emitted = 0
        for query in queries:
            for result in self._search(query, start.isoformat(), end.isoformat()):
                url = result.get("url") if isinstance(result, dict) else None
                if not isinstance(url, str) or not url.startswith(("https://", "http://")) or url in seen:
                    continue
                seen.add(url)
                # Only the news index dates its results; an undated page cannot pass the leakage guard.
                published = parse_published({"published_date": result.get("published_date")}, None)
                text = result.get("raw_content") or result.get("content")
                if (
                    published is None
                    or published >= question.forecast_date
                    or not isinstance(text, str)
                    or not text.strip()
                ):
                    continue
                yield Doc(
                    question_id=question.id,
                    doc_id=hashlib.sha256(f"{question.id}\n{url}".encode()).hexdigest(),
                    url=url,
                    title=str(result.get("title") or ""),
                    published_date=published,
                    text=text,
                    source_query=query,
                    provider="tavily",
                )
                emitted += 1
                if emitted >= max_docs:
                    return

    def _search(self, query: str, start: str, end: str) -> list:
        # A basic search costs one credit whatever it returns.
        if self.credits_used + 1 > self.credit_cap:
            self.budget_exhausted = True
            raise CreditBudgetExceeded("Tavily credit ceiling reached; partial corpus retained")
        self.credits_used += 1
        self.budget_exhausted = self.credits_used >= self.credit_cap
        try:
            response = self.session.post(
                SEARCH_URL,
                headers=self._headers,
                json={
                    "query": query,
                    "topic": "news",
                    "search_depth": "basic",
                    "start_date": start,
                    "end_date": end,
                    "max_results": RESULTS_PER_QUERY,
                    "include_raw_content": "markdown",
                },
                timeout=60,
            )
        except requests.RequestException:
            raise RuntimeError("Tavily search request failed; reserved credit retained") from None
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"Tavily search returned HTTP {response.status_code}")
        try:
            results = response.json().get("results")
        except (ValueError, AttributeError):
            raise RuntimeError("Tavily search returned invalid JSON") from None
        if not isinstance(results, list):
            raise RuntimeError("Tavily search returned an invalid result list")
        return results
