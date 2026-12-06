"""The teacher's spending ceiling."""

from types import SimpleNamespace

import pytest

from forecaster.sft.spend import SpendLimitReached, SpendMeter


def _client(prompt_tokens=1000, completion_tokens=100, usage=True):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        reported = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        return SimpleNamespace(choices=[], usage=reported if usage else None)

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def test_meter_charges_prompt_and_completion_tokens():
    client, _ = _client()
    meter = SpendMeter(client, prompt_price=0.001, completion_price=0.01, max_spend=100)
    meter.chat.completions.create(model="m")
    assert meter.spent == pytest.approx(2.0)
    assert meter.requests == 1


def test_meter_refuses_requests_once_the_ceiling_is_reached():
    client, calls = _client()
    meter = SpendMeter(client, prompt_price=0.001, completion_price=0.01, max_spend=3)
    meter.chat.completions.create(model="m")
    meter.chat.completions.create(model="m")
    with pytest.raises(SpendLimitReached):
        meter.chat.completions.create(model="m")
    assert len(calls) == 2


def test_meter_refuses_an_endpoint_that_reports_no_usage():
    client, _ = _client(usage=False)
    with pytest.raises(RuntimeError, match="no token usage"):
        SpendMeter(client, 0.001, 0.01, 1).chat.completions.create(model="m")
