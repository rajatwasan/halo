"""GDELT DOC 2.0 discovery and article extraction before each forecast cutoff."""

import hashlib
from collections.abc import Iterator
from datetime import timedelta

import requests
import trafilatura

from forecaster.data.corpus.dates import parse_published
from forecaster.schema import Doc, Question


class GdeltProvider:
    def __init__(self, session=None):
        self.session = session if session is not None else requests.Session()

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
            try:
                response = self.session.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params, timeout=60)
            except requests.RequestException:
                raise RuntimeError("GDELT discovery request failed") from None
            if not 200 <= response.status_code < 300:
                raise RuntimeError(f"GDELT discovery returned HTTP {response.status_code}")
            try:
                listing = response.json()
            except ValueError:
                raise RuntimeError("GDELT discovery returned invalid JSON") from None
            if not isinstance(listing, dict) or not isinstance(listing.get("articles", []), list):
                raise RuntimeError("GDELT discovery returned an invalid article list")
            for article in listing.get("articles", []):
                if not isinstance(article, dict):
                    continue
                url = article.get("url")
                if not isinstance(url, str) or not url.startswith(("https://", "http://")) or url in seen:
                    continue
                seen.add(url)
                try:
                    page = self.session.get(url, timeout=60)
                except requests.RequestException:
                    continue
                if not 200 <= page.status_code < 300:
                    continue
                published = parse_published(article, page.text)
                if published is None or published >= question.forecast_date:
                    continue
                text = trafilatura.extract(page.text, include_comments=False, include_tables=False)
                if not text:
                    continue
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
