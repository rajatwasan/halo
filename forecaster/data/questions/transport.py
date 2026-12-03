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


def get_json(url: str, params: dict | None = None) -> dict | list:
    """Fetch public JSON; optionally cache raw responses under FORECASTER_HTTP_CACHE."""
    if params:
        url += ("&" if "?" in url else "?") + urlencode({k: v for k, v in params.items() if v is not None})
    cache_root = os.environ.get("FORECASTER_HTTP_CACHE")
    cache = Path(cache_root) / (hashlib.sha256(url.encode()).hexdigest() + ".json") if cache_root else None
    if cache is not None and cache.exists():
        return json.loads(cache.read_text())
    request = Request(url, headers={"User-Agent": "halo-forecaster-dataset/1.0", "Accept": "application/json"})
    for attempt in range(4):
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
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            wait = error.headers.get("Retry-After", "")
            try:
                delay = float(wait)
            except ValueError:
                try:
                    delay = (parsedate_to_datetime(wait) - datetime.now(UTC)).total_seconds()
                except (ValueError, TypeError):
                    delay = 2**attempt
            if delay > 60:
                raise
            time.sleep(max(0, delay))
        except URLError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Public JSON request exhausted retries")
