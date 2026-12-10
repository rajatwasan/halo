"""A document that names a date after its question's forecast date is dropped, unless the date was still ahead when
the page was fetched."""

import json
from dataclasses import replace
from datetime import date, timedelta

import pytest

from forecaster.data.corpus import later_dates
from forecaster.data.corpus.later_dates import drop_later_dated, has_later_date, named_dates
from forecaster.schema import Doc, read_jsonl, write_jsonl

FORECAST = date(2026, 7, 14)
FETCHED = date(2026, 12, 6)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The vote was held on October 27, 2026.", [date(2026, 10, 27)]),
        ("Updated 3rd Sept. 2026 with the result", [date(2026, 9, 3)]),
        ("as of 2026-08-01 the token trades", [date(2026, 8, 1)]),
        ("Oct 5 2026 and 5 October 2026", [date(2026, 10, 5), date(2026, 10, 5)]),
        ("in October 2026, or on October 27", []),
        ("February 30, 2026 is no date", []),
        ("may 2026 bring luck", []),
    ],
)
def test_named_dates_reads_full_dates_only(text, expected):
    assert named_dates(text) == expected


@pytest.mark.parametrize(
    ("text", "later"),
    [
        ("Polls closed on July 20, 2026.", True),
        ("The launch happened on 2026-12-06.", True),
        ("Polls from July 13, 2026 show a tie.", False),
        ("The forecast is made on July 14, 2026.", False),
        ("The court rules on December 7, 2026.", False),  # still ahead when the page was fetched: a plan
        ("No date at all.", False),
    ],
)
def test_has_later_date_is_bounded_by_the_forecast_and_the_fetch(text, later):
    assert has_later_date(text, FORECAST, FETCHED) is later


def test_drop_later_dated_uses_each_documents_own_question(questions, docs):
    question = next(q for q in questions if any(d.question_id == q.id for d in docs))
    doc = next(d for d in docs if d.question_id == question.id)
    day_after = (question.forecast_date + timedelta(days=1)).strftime("%B %d, %Y")
    in_text = replace(doc, doc_id="in-text", text=f"It ended on {day_after}.")
    in_title = replace(doc, doc_id="in-title", title=f"Result, {day_after}", text="Background.")
    clean = replace(doc, doc_id="clean", text="Background before the event.")
    fetched = question.forecast_date + timedelta(days=30)
    assert drop_later_dated(questions, [in_text, in_title, clean], fetched) == [clean]
    with pytest.raises(ValueError, match="no-such-question"):
        drop_later_dated(questions, [replace(clean, question_id="no-such-question")], fetched)


def test_main_writes_the_kept_documents_and_the_counts(questions, docs, tmp_path):
    question = next(q for q in questions if any(d.question_id == q.id for d in docs))
    doc = next(d for d in docs if d.question_id == question.id)
    day_after = (question.forecast_date + timedelta(days=1)).isoformat()
    only = [replace(doc, doc_id="later", text=f"Settled on {day_after}.")]
    write_jsonl(tmp_path / "q.jsonl", questions)
    write_jsonl(tmp_path / "c.jsonl", only)
    stats = later_dates.main(
        str(tmp_path / "q.jsonl"),
        str(tmp_path / "c.jsonl"),
        str(tmp_path / "out.jsonl"),
        date.fromisoformat(day_after),
    )
    assert read_jsonl(tmp_path / "out.jsonl", Doc) == []
    assert (stats["n_docs"], stats["n_dropped"], stats["n_questions_left_empty"]) == (1, 1, 1)
    assert json.loads((tmp_path / "out.later-dates.json").read_text()) == stats
