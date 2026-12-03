"""Sampling, filtering and split invariants for the question dataset."""

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest

from forecaster.data.questions.build import cap_categories, prepare_questions, split_for_date
from forecaster.data.questions.dedupe import assign_groups
from forecaster.data.questions.records import build_question, parse_datetime, probability_before, sample_forecast_date


def test_forecast_date_in_20_80_window_and_seeded():
    opened, closed = date(2026, 1, 1), date(2026, 4, 11)
    samples = [sample_forecast_date(opened, closed, str(i), seed=1234) for i in range(100)]
    assert samples == [sample_forecast_date(opened, closed, str(i), seed=1234) for i in range(100)]
    assert all(20 <= (d - opened).days <= 80 for d in samples)
    assert len(set(samples)) > 30
    assert samples != [sample_forecast_date(opened, closed, str(i), seed=42) for i in range(100)]


def test_market_prob_at_forecast_date():
    cutoff = date(2026, 3, 1)
    points = [(datetime(2026, 2, 28, hour, tzinfo=UTC), p) for hour, p in [(20, 0.3), (23, 0.7)]]
    points += [(datetime(2026, 3, 1, tzinfo=UTC), 1.0)]
    assert probability_before(list(reversed(points)), cutoff) == 0.7
    assert probability_before(points[-1:], cutoff) is None


@pytest.mark.parametrize("value", [None, "", "garbage", "2026-13-01", "2026-03-01T12:00:00", True])
def test_bad_or_timezone_missing_dates_dropped(value):
    assert parse_datetime(value) is None


def test_timezone_normalized_before_price_comparison():
    assert parse_datetime("2026-03-01T00:30:00+02:00") == datetime(2026, 2, 28, 22, 30, tzinfo=UTC)


def test_filters_drop_extreme_and_low_volume(questions):
    q = replace(questions[0], category="politics")
    candidates = [
        replace(q, id=str(i), title=f"unique{i}", category=c, dedupe_group=str(i))
        for i, c in enumerate(["politics", "economy", "science", "sports"])
    ]
    rejected = [
        replace(q, id=f"bad{i}", market_prob=p, volume=v)
        for i, (p, v) in enumerate([(0.049, 1000), (0.951, 1000), (0.5, 1), (None, 1000), (float("nan"), 1000)])
    ]
    kept = prepare_questions(candidates + rejected, min_volume=100)
    assert {q.id for q in kept} == {"0", "1", "2", "3"}


def test_category_cap_25pct(questions):
    q = questions[0]
    candidates = [
        replace(q, id=str(i), category=c)
        for i, c in enumerate(
            ["politics"] * 60 + ["science"] * 12 + ["economy"] * 10 + ["sports"] * 8 + ["technology"] * 5
        )
    ]
    kept = cap_categories(candidates)
    assert len(kept) > 0
    assert all(sum(q.category == c for q in kept) / len(kept) <= 0.25 for c in {q.category for q in kept})
    assert cap_categories([q]) == []


def test_dedupe_group_single_split(questions):
    a = replace(
        questions[0],
        id="polymarket:a",
        source="polymarket",
        title="Will Alice win the 2026 mayor election?",
        close_date=date(2026, 9, 1),
        resolve_date=date(2026, 8, 31),
        category="politics",
    )
    b = replace(
        a, id="kalshi:b", source="kalshi", title="Will Alice win 2026 mayor election", resolve_date=date(2026, 9, 1)
    )
    grouped = assign_groups([b, a])
    assert len({q.dedupe_group for q in grouped}) == 1
    kept = prepare_questions(grouped, category_cap=False, min_volume=0)
    assert len(kept) == 1
    assert len({split_for_date(q.resolve_date) for q in kept}) == 1
    assert kept[0].split == split_for_date(kept[0].resolve_date)


def test_dedupe_obeys_close_window_and_transitive_links(questions):
    a = replace(questions[0], id="a", title="Will Alice win the 2026 mayor election?", close_date=date(2026, 9, 1))
    b = replace(
        a, id="b", title="Will Alice win the 2026 mayor election", close_date=a.close_date + timedelta(days=14)
    )
    c = replace(b, id="c", close_date=b.close_date + timedelta(days=14))
    d = replace(c, id="d", close_date=c.close_date + timedelta(days=15))
    grouped = assign_groups([a, b, c, d])
    assert grouped[0].dedupe_group == grouped[2].dedupe_group
    assert grouped[0].dedupe_group != grouped[3].dedupe_group
    assert {q.id: q.dedupe_group for q in grouped} == {q.id: q.dedupe_group for q in assign_groups([d, c, b, a])}


@pytest.mark.parametrize(
    ("resolved", "expected"),
    [
        ("2026-08-31", "train"),
        ("2026-09-01", "val"),
        ("2026-09-30", "val"),
        ("2026-10-01", "test"),
        ("2026-12-01", "test"),
        ("2026-12-02", None),
        ("2026-12-03", "fresh"),
        ("2026-12-17", "fresh"),
        ("2026-12-18", None),
    ],
)
def test_split_assignment_by_resolve_date(resolved, expected):
    assert split_for_date(date.fromisoformat(resolved)) == expected


def test_build_question_rejects_resolution_before_close():
    assert (
        build_question(
            source="x",
            market_id="1",
            title="Question?",
            criteria="",
            opened="2026-01-01",
            closed="2026-02-01",
            resolved="2026-01-31",
            outcome=1,
            history=[],
            volume=100,
            category="science",
            url="https://example.com",
        )
        is None
    )
