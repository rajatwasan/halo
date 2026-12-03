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
