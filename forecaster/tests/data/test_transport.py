"""Retry behaviour of the public JSON transport."""

import io
from email.message import Message
from urllib.error import HTTPError

import pytest

from forecaster.data.questions import transport


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _rate_limited(headers: dict) -> HTTPError:
    message = Message()
    for key, value in headers.items():
        message[key] = value
    return HTTPError("https://example.test", 429, "Too Many Requests", message, None)


def test_rate_limit_waits_for_the_reported_bucket_refill(monkeypatch):
    outcomes = [_rate_limited({"x-ratelimit-reset": "2.5"}), _Response(b'{"ok": true}')]
    sleeps = []

    def urlopen(request, timeout):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(transport, "urlopen", urlopen)
    monkeypatch.setattr(transport.time, "sleep", sleeps.append)
    assert transport.get_json("https://example.test") == {"ok": True}
    assert sleeps == [2.5]


def test_read_timeout_is_retried(monkeypatch):
    outcomes = [TimeoutError("read timed out"), _Response(b"[1]")]

    def urlopen(request, timeout):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(transport, "urlopen", urlopen)
    monkeypatch.setattr(transport.time, "sleep", lambda seconds: None)
    assert transport.get_json("https://example.test") == [1]


def test_persistent_rate_limit_raises_after_the_last_attempt(monkeypatch):
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        raise _rate_limited({})

    monkeypatch.setattr(transport, "urlopen", urlopen)
    monkeypatch.setattr(transport.time, "sleep", lambda seconds: None)
    with pytest.raises(HTTPError):
        transport.get_json("https://example.test")
    assert len(calls) == transport.ATTEMPTS
