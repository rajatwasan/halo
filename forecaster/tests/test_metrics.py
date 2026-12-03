import math

import pytest

from forecaster.metrics import brier, ece, log_loss, summarize
from forecaster.schema import Trajectory


def _traj(qid, p, y, finish="answer", tools=1):
    b = None if p is None else brier(p, y)
    return Trajectory(
        question_id=qid,
        model="m",
        seed=0,
        messages=[],
        probability=p,
        outcome=y,
        brier=b,
        n_tool_calls=tools,
        finish=finish,
    )


def test_brier():
    assert brier(0.8, 1) == pytest.approx(0.04)
    assert brier(0.8, 0) == pytest.approx(0.64)


def test_brier_clamps_extremes():
    assert brier(1.0, 0) == pytest.approx(0.99**2)


def test_log_loss_is_finite_at_extremes():
    assert math.isfinite(log_loss(0.0, 1))
    assert log_loss(0.9, 1) == pytest.approx(-math.log(0.9))


def test_ece_perfect():
    assert ece([0.0, 1.0], [0, 1]) == 0.0


def test_ece_overconfident():
    assert ece([0.9, 0.9], [0, 0]) == pytest.approx(0.9)


def test_summarize_counts_format_failures_as_invalid():
    trajs = [_traj("a", 0.8, 1), _traj("b", 0.2, 0), _traj("c", None, 1, finish="format_error")]
    s = summarize(trajs)
    assert s["n"] == 3 and s["n_valid"] == 2
    assert s["format_fail_rate"] == pytest.approx(1 / 3)
    assert s["brier"] == pytest.approx(0.04)
    assert s["market_brier"] is None


def test_summarize_invalid_answers_score_as_coin_flip_in_strict_brier():
    s = summarize([_traj("a", 0.8, 1), _traj("c", None, 1, finish="format_error")])
    assert s["brier_strict"] == pytest.approx((0.04 + 0.25) / 2)


def test_summarize_market_brier_over_same_questions():
    s = summarize([_traj("a", 0.8, 1), _traj("b", 0.2, 0)], market={"a": 0.6, "b": 0.5, "z": 0.1})
    assert s["market_brier"] == pytest.approx((0.16 + 0.25) / 2)
