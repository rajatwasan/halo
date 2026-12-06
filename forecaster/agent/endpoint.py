"""A stdlib client for an OpenAI-compatible ``/chat/completions`` endpoint (vLLM, Nebius, OpenRouter).

It answers ``chat.completions.create(**kwargs)`` with the response JSON as nested attribute objects, the shape the
OpenAI SDK returns, so the eval and live paths install nothing beyond the Halo image.
"""

import http.client
import json
import logging
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

logger = logging.getLogger(__name__)

# 529 is "overloaded" on Nebius and several other OpenAI-compatible hosts.
RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})


class ChatEndpoint:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 600.0,
        max_attempts: int = 6,
        backoff: float = 2.0,
    ):
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._backoff = backoff
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs) -> SimpleNamespace:
        """POST ``kwargs`` as the request body; retry rate limits, server errors, dropped connections and truncated
        bodies, then raise."""
        body = json.dumps(kwargs).encode()
        attempt = 0
        while True:
            attempt += 1
            request = urllib.request.Request(self._url, data=body, headers=self._headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as response:
                    return json.loads(response.read(), object_hook=lambda d: SimpleNamespace(**d))
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code not in RETRY_STATUS or attempt == self._max_attempts:
                    raise RuntimeError(f"{self._url} answered HTTP {e.code}: {detail}") from e
                logger.warning("HTTP %d from %s (attempt %d): %s", e.code, self._url, attempt, detail)
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                json.JSONDecodeError,
                TimeoutError,
                ConnectionError,
            ) as e:
                if attempt == self._max_attempts:
                    raise
                logger.warning("Request to %s failed (attempt %d): %r", self._url, attempt, e)
            time.sleep(self._backoff * 2 ** (attempt - 1))
