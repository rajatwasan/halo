import pytest

from forecaster.agent.parse import parse_probability
from forecaster.env.reward import brier_reward


def test_grade_valid_answer():
    assert brier_reward(parse_probability("<probability>0.8</probability>"), 1) == pytest.approx(0.96)


@pytest.mark.parametrize(
    "answer",
    [
        "I think 70%",
        "<probability>1.3</probability>",
        "<probability>nan</probability>",
        "<probability>70%</probability>",
        "",
    ],
)
def test_grade_invalid_answer_is_zero(answer):
    assert brier_reward(parse_probability(answer), 1) == 0.0


def test_a_confident_miss_still_scores_above_an_invalid_answer():
    assert brier_reward(parse_probability("<probability>1.0</probability>"), 0) > 0.0
