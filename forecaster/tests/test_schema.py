from datetime import date

from forecaster.schema import Question, Trajectory, read_jsonl, write_jsonl


def test_fixture_dates_are_parsed(questions):
    q = questions[0]
    assert q.forecast_date == date(2026, 3, 1)
    assert isinstance(q.resolve_date, date)


def test_nullable_fields_stay_none(questions):
    fresh = next(q for q in questions if q.split == "fresh")
    assert fresh.outcome is None
    assert next(q for q in questions if q.source == "metaculus").market_prob is None


def test_jsonl_roundtrip(tmp_path, questions):
    path = tmp_path / "q.jsonl"
    write_jsonl(path, questions)
    assert read_jsonl(path, Question) == questions


def test_trajectory_roundtrip(tmp_path):
    t = Trajectory(
        question_id="pm-001",
        model="m",
        seed=0,
        messages=[{"role": "user", "content": "hi"}],
        probability=0.3,
        outcome=0,
        brier=0.09,
        n_tool_calls=2,
        finish="answer",
    )
    write_jsonl(tmp_path / "t.jsonl", [t])
    assert read_jsonl(tmp_path / "t.jsonl", Trajectory) == [t]
