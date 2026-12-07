from dataclasses import replace
from datetime import date

from forecaster.agent.prompt import SYSTEM_PROMPT, TOOLS, render_question


def test_tools_are_search_and_read():
    names = [t["function"]["name"] for t in TOOLS]
    assert names == ["search", "read"]
    assert TOOLS[0]["function"]["parameters"]["required"] == ["query"]
    assert TOOLS[1]["function"]["parameters"]["required"] == ["url"]


def test_system_prompt_names_answer_tag():
    assert "<probability>" in SYSTEM_PROMPT


def test_render_question_states_today_and_hides_outcome_and_price(questions):
    q = questions[0]
    s = render_question(q)
    assert q.title in s and q.criteria in s
    assert "2026-03-01" in s
    assert str(q.market_prob) not in s
    assert "outcome" not in s.lower()


def test_render_question_shows_the_scheduled_close_not_the_early_resolution_day(questions):
    q = replace(questions[0], scheduled_close_date=date(2027, 1, 31))
    assert q.close_date != q.scheduled_close_date
    s = render_question(q)
    assert "The question closes on 2027-01-31." in s
    assert q.close_date.isoformat() not in s.replace(q.criteria, "")


def test_render_question_falls_back_to_the_close_date_when_no_schedule_is_stored(questions):
    q = replace(questions[0], scheduled_close_date=None)
    assert f"The question closes on {q.close_date.isoformat()}." in render_question(q)
