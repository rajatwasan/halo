"""Date-bounded Firecrawl search and scrape with a per-run credit ceiling."""

import hashlib
import logging
import math
import os
import time
from collections.abc import Iterator
from datetime import timedelta

import requests

from forecaster.data.corpus.dates import parse_published
from forecaster.schema import Doc, Question

logger = logging.getLogger(__name__)

RATE_LIMIT_ATTEMPTS = 4
RATE_LIMIT_MAX_WAIT = 120.0
# Statuses that condemn the account or request shape, not the page: they stop the build.
ACCOUNT_STATUS = frozenset({400, 401, 402, 429})


def _retry_after(response) -> float:
    """Seconds Firecrawl asks a rate-limited client to wait, from its JSON body or Retry-After header."""
    try:
        wait = float(response.json().get("retry_after_seconds"))
    except (ValueError, TypeError, AttributeError):
        try:
            wait = float(response.headers.get("retry-after"))
        except (ValueError, TypeError, AttributeError):
            wait = 60.0
    return min(max(wait, 1.0), RATE_LIMIT_MAX_WAIT)


class CreditBudgetExceeded(RuntimeError):
    """The next Firecrawl request cannot fit within the remaining credits."""


class PageUnavailable(RuntimeError):
    """Firecrawl could not scrape one page (blocked site, missing page, upstream failure); the corpus skips it."""


class FirecrawlProvider:
    def __init__(self, api_key: str, credit_cap: int = 2000, session=None):
        if not api_key:
            raise ValueError("Set FIRECRAWL_API_KEY before building Firecrawl corpora")
        if type(credit_cap) is not int or not 0 <= credit_cap <= 6000:
            raise ValueError("FIRECRAWL_CREDIT_CAP must be an integer between 0 and 6000")
        self.credit_cap = credit_cap
        self.credits_used = 0
        self.budget_exhausted = False
        self.pages_unavailable = 0
        self.session = session if session is not None else requests.Session()
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    @classmethod
    def from_env(cls):
        try:
            credit_cap = int(os.environ.get("FIRECRAWL_CREDIT_CAP", "2000"))
        except ValueError:
            raise ValueError("FIRECRAWL_CREDIT_CAP must be an integer between 0 and 6000") from None
        return cls(os.environ.get("FIRECRAWL_API_KEY", ""), credit_cap=credit_cap)

    def fetch(self, question: Question, queries: list[str], max_docs: int = 30) -> Iterator[Doc]:
        if max_docs <= 0:
            return
        start = question.forecast_date - timedelta(days=90)
        end = question.forecast_date - timedelta(days=1)
        seen = set()
        emitted = 0
        for query in queries:
            payload = {
                "query": query,
                "limit": 5,
                "sources": ["web"],
                "tbs": f"cdr:1,cd_min:{start:%m/%d/%Y},cd_max:{end:%m/%d/%Y}",
            }
            data = self._request("search", payload, reserved=2).get("data", {})
            if not isinstance(data, dict) or not isinstance(data.get("web", []), list):
                raise RuntimeError("Firecrawl search returned an invalid web result list")
            for result in data.get("web", [])[:5]:
                if not isinstance(result, dict):
                    continue
                url = result.get("url")
                if not isinstance(url, str) or not url.startswith(("https://", "http://")) or url in seen:
                    continue
                seen.add(url)
                try:
                    scraped = self._request(
                        "scrape",
                        {"url": url, "formats": ["markdown", "rawHtml"], "onlyMainContent": True, "proxy": "basic"},
                        reserved=1,
                    ).get("data", {})
                except PageUnavailable as e:
                    self.pages_unavailable += 1
                    logger.warning("Skipping %s: %s (%d pages skipped so far)", url, e, self.pages_unavailable)
                    continue
                if not isinstance(scraped, dict):
                    raise RuntimeError("Firecrawl scrape returned an invalid document")
                metadata = scraped.get("metadata", {})
                if not isinstance(metadata, dict):
                    metadata = {}
                published = parse_published(metadata, scraped.get("rawHtml"))
                text = scraped.get("markdown")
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
                    title=str(metadata.get("title") or result.get("title") or ""),
                    published_date=published,
                    text=text,
                    source_query=query,
                    provider="firecrawl",
                )
                emitted += 1
                if emitted >= max_docs:
                    return

    def _request(self, operation: str, payload: dict, reserved: int) -> dict:
        if self.credits_used + reserved > self.credit_cap:
            self.budget_exhausted = True
            raise CreditBudgetExceeded("Firecrawl credit ceiling reached; partial corpus retained")
        # Reserve before sending: even a timed-out request may have been billed.
        self.credits_used += reserved
        self.budget_exhausted = self.credits_used >= self.credit_cap
        # A rate-limited request is refused unbilled, so it is retried under the one reservation.
        for attempt in range(RATE_LIMIT_ATTEMPTS):
            try:
                response = self.session.post(
                    f"https://api.firecrawl.dev/v2/{operation}",
                    headers=self._headers,
                    json=payload,
                    timeout=60,
                )
            except requests.RequestException:
                raise RuntimeError(f"Firecrawl {operation} request failed; reserved credits retained") from None
            if response.status_code != 429 or attempt == RATE_LIMIT_ATTEMPTS - 1:
                break
            time.sleep(_retry_after(response))
        if operation == "scrape" and response.status_code >= 400 and response.status_code not in ACCOUNT_STATUS:
            raise PageUnavailable(f"Firecrawl scrape returned HTTP {response.status_code}")
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"Firecrawl {operation} returned HTTP {response.status_code}")
        try:
            result = response.json()
        except ValueError:
            raise RuntimeError(f"Firecrawl {operation} returned invalid JSON") from None
        if not isinstance(result, dict) or result.get("success") is not True:
            raise RuntimeError(f"Firecrawl {operation} reported failure")
        charges = [result.get("creditsUsed")]
        data = result.get("data")
        if isinstance(data, dict):
            charges.append(data.get("creditsUsed"))
            metadata = data.get("metadata")
            if isinstance(metadata, dict):
                charges.append(metadata.get("creditsUsed"))
        reported = max(
            (cost for cost in charges if isinstance(cost, (int, float)) and math.isfinite(cost)), default=reserved
        )
        if reported > reserved:
            self.credits_used += math.ceil(reported) - reserved
            self.budget_exhausted = self.credits_used >= self.credit_cap
            if self.credits_used > self.credit_cap:
                raise CreditBudgetExceeded("Firecrawl reported charges above reservation; stopping all requests")
        return result
