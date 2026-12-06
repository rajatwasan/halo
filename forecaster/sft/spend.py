"""A spending ceiling for a chat endpoint, metered from the token usage each response reports."""

import threading
from types import SimpleNamespace


class SpendLimitReached(RuntimeError):
    """The run's metered spend reached its ceiling; no further request is sent."""


class SpendMeter:
    """Wrap an OpenAI-compatible client and refuse requests once ``max_spend`` dollars are metered.

    Prices are dollars per token. Cached input is charged at the full prompt price, so the meter never
    reads below the bill. Requests already in flight when the ceiling is reached still complete.
    """

    def __init__(self, client, prompt_price: float, completion_price: float, max_spend: float):
        if prompt_price < 0 or completion_price < 0 or max_spend <= 0:
            raise ValueError("Prices must be non-negative and max_spend positive")
        self._client = client
        self._prompt_price = prompt_price
        self._completion_price = completion_price
        self._lock = threading.Lock()
        self.max_spend = max_spend
        self.spent = 0.0
        self.requests = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        with self._lock:
            if self.spent >= self.max_spend:
                raise SpendLimitReached(f"Metered spend ${self.spent:.2f} reached the ${self.max_spend:.2f} ceiling")
        response = self._client.chat.completions.create(**kwargs)
        usage = getattr(response, "usage", None)
        if usage is None:
            raise RuntimeError("The endpoint reported no token usage, so its spend cannot be metered")
        with self._lock:
            self.spent += usage.prompt_tokens * self._prompt_price + usage.completion_tokens * self._completion_price
            self.requests += 1
        return response
