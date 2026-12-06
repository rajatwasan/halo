"""Cached public JSON requests with bounded retries and rate-limit handling."""

import hashlib
import json
import logging
import os
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)
ATTEMPTS = 8


def get_json(url: str, params: dict | None = None) -> dict | list:
    """Fetch public JSON; optionally cache raw responses under FORECASTER_HTTP_CACHE."""
    if params:
        url += ("&" if "?" in url else "?") + urlencode({k: v for k, v in params.items() if v is not None})
    cache_root = os.environ.get("FORECASTER_HTTP_CACHE")
    cache = Path(cache_root) / (hashlib.sha256(url.encode()).hexdigest() + ".json") if cache_root else None
    if cache is not None and cache.exists():
        return json.loads(cache.read_text())
    request = Request(url, headers={"User-Agent": "halo-forecaster-dataset/1.0", "Accept": "application/json"})
    for attempt in range(ATTEMPTS):
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.load(response)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache.with_suffix(".tmp")
                temporary.write_text(json.dumps(payload), encoding="utf-8")
                temporary.replace(cache)
            return payload
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == ATTEMPTS - 1:
                raise
            # Kalshi reports its token-bucket refill time here and sends no Retry-After.
            wait = error.headers.get("Retry-After") or error.headers.get("x-ratelimit-reset") or ""
            try:
                delay = float(wait)
            except ValueError:
                try:
                    delay = (parsedate_to_datetime(wait) - datetime.now(UTC)).total_seconds()
                except (ValueError, TypeError):
                    delay = min(2**attempt, 30)
            if delay > 60:
                raise
            time.sleep(max(0, delay))
        except (URLError, TimeoutError, ConnectionError):
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(min(2**attempt, 30))
    raise RuntimeError("Public JSON request exhausted retries")
