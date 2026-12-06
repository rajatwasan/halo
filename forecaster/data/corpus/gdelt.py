"""GDELT DOC 2.0 discovery and article extraction before each forecast cutoff."""

import hashlib
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import requests
import trafilatura

from forecaster.data.corpus.dates import parse_published
from forecaster.schema import Doc, Question

# GDELT refuses more than one discovery request every five seconds.
DISCOVERY_INTERVAL = 5.5
DISCOVERY_ATTEMPTS = 6
PAGE_TIMEOUT = 20
PAGE_WORKERS = 8


class GdeltProvider:
    def __init__(self, session=None):
        self.session = session if session is not None else requests.Session()
        self._last_discovery = 0.0

    @classmethod
    def from_env(cls):
        """GDELT takes no key; the builder constructs every provider this way."""
        return cls()

    def _discover(self, params: dict) -> list:
        for attempt in range(DISCOVERY_ATTEMPTS):
            time.sleep(max(0.0, self._last_discovery + DISCOVERY_INTERVAL - time.monotonic()))
            try:
                response = self.session.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params, timeout=60)
            except requests.RequestException:
                raise RuntimeError("GDELT discovery request failed") from None
            finally:
                self._last_discovery = time.monotonic()
            if response.status_code != 429 or attempt == DISCOVERY_ATTEMPTS - 1:
                break
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"GDELT discovery returned HTTP {response.status_code}")
        try:
            listing = response.json()
        except ValueError:
            raise RuntimeError("GDELT discovery returned invalid JSON") from None
        if not isinstance(listing, dict) or not isinstance(listing.get("articles", []), list):
            raise RuntimeError("GDELT discovery returned an invalid article list")
        return listing.get("articles", [])

    def _page(self, url: str) -> str | None:
        try:
            page = self.session.get(url, timeout=PAGE_TIMEOUT)
        except requests.RequestException:
            return None
        return page.text if 200 <= page.status_code < 300 else None

    def fetch(self, question: Question, queries: list[str], max_docs: int = 30) -> Iterator[Doc]:
        if max_docs <= 0:
            return
        start = question.forecast_date - timedelta(days=90)
        end = question.forecast_date - timedelta(days=1)
        seen = set()
        emitted = 0
        for query in queries:
            params = {
                "query": query,
                "mode": "artlist",
                "format": "json",
                "maxrecords": min(max_docs, 250),
                "startdatetime": f"{start:%Y%m%d}000000",
                "enddatetime": f"{end:%Y%m%d}235959",
                "sort": "HybridRel",
            }
            articles = []
            for article in self._discover(params):
                url = article.get("url") if isinstance(article, dict) else None
                if isinstance(url, str) and url.startswith(("https://", "http://")) and url not in seen:
                    seen.add(url)
                    articles.append(article)
            with ThreadPoolExecutor(PAGE_WORKERS) as pool:
                pages = list(pool.map(self._page, [article["url"] for article in articles]))
            for article, html in zip(articles, pages, strict=True):
                if html is None:
                    continue
                published = parse_published(article, html)
                if published is None or published >= question.forecast_date:
                    continue
                text = trafilatura.extract(html, include_comments=False, include_tables=False)
                if not text:
                    continue
                url = article["url"]
                yield Doc(
                    question_id=question.id,
                    doc_id=hashlib.sha256(f"{question.id}\n{url}".encode()).hexdigest(),
                    url=url,
                    title=str(article.get("title") or ""),
                    published_date=published,
                    text=text,
                    source_query=query,
                    provider="gdelt",
                )
                emitted += 1
                if emitted >= max_docs:
                    return
