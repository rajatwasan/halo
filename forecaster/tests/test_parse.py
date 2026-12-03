import pytest

from forecaster.agent.parse import parse_probability


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("reasoning... <probability>0.73</probability>", 0.73),
        ("<probability> .5 </probability>", 0.5),
        ("<probability>0.999</probability>", 0.99),
        ("<probability>0</probability>", 0.01),
        ("<probability>0.2</probability> wait <probability>0.4</probability>", 0.4),
    ],
)
def test_parse_probability_valid(text, expected):
    assert parse_probability(text) == pytest.approx(expected)


@pytest.mark.parametrize(
    "text",
    [
        "I think 70%",
        "<probability>1.3</probability>",
        "<probability>nan</probability>",
        "<probability>70%</probability>",
        "<probability>-0.1</probability>",
        "",
        None,
    ],
)
def test_parse_probability_invalid(text):
    assert parse_probability(text) is None
