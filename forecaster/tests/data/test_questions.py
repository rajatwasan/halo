"""Sampling, filtering and split invariants for the question dataset."""

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pytest

from forecaster.data.questions import build
from forecaster.data.questions.build import cap_categories, prepare_questions, split_for_date
from forecaster.data.questions.dedupe import assign_groups
from forecaster.data.questions.records import build_question, parse_datetime, probability_before, sample_forecast_date
from forecaster.data.questions.reschedule import reschedule
from forecaster.schema import read_jsonl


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
        close_date=date(2026, 8, 30),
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


def test_future_fresh_snapshot_dropped(questions):
    q = replace(
        questions[0],
        source="manifold",
        open_date=date(2026, 12, 1),
        close_date=date(2026, 12, 17),
        resolve_date=date(2026, 12, 17),
        forecast_date=date(2026, 12, 10),
        outcome=None,
    )
    assert prepare_questions([q], min_volume=0, category_cap=False, as_of=date(2026, 12, 2)) == []


def test_builder_writes_all_splits_and_samples(questions, monkeypatch, tmp_path):
    rows = []
    for index, (split, resolved) in enumerate(
        [
            ("train", date(2026, 8, 31)),
            ("val", date(2026, 9, 1)),
            ("test", date(2026, 10, 1)),
            ("fresh", date(2026, 12, 10)),
        ]
    ):
        for category in ["politics", "economy", "science", "sports"]:
            identifier = f"unique{index}{category}"
            rows.append(
                replace(
                    questions[0],
                    id=identifier,
                    title=identifier,
                    source="polymarket",
                    category=category,
                    close_date=resolved,
                    resolve_date=resolved,
                    outcome=None if split == "fresh" else 1,
                    volume=1000,
                )
            )
    for adapter in [build.polymarket, build.kalshi, build.manifold, build.metaculus]:
        monkeypatch.setattr(adapter, "fetch_resolved", lambda *args, **kwargs: [])
        monkeypatch.setattr(adapter, "fetch_open", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        build.polymarket, "fetch_resolved", lambda *args, **kwargs: [q for q in rows if q.outcome is not None]
    )
    monkeypatch.setattr(build.polymarket, "fetch_open", lambda *args, **kwargs: [q for q in rows if q.outcome is None])
    build.main(str(tmp_path), date(2025, 6, 1), date(2026, 12, 17), as_of=date(2026, 12, 2))
    for split in ["train", "val", "test", "fresh"]:
        written = read_jsonl(tmp_path / f"{split}.jsonl", type(questions[0]))
        assert len(written) == 4
        assert {q.split for q in written} == {split}
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "complete"
    assert all(len(samples) == 4 for samples in report["samples"].values())
    assert report["as_of"] == "2026-12-02"


def test_builder_records_source_failure_and_does_not_upload(monkeypatch, tmp_path):
    for adapter in [build.polymarket, build.kalshi, build.manifold, build.metaculus]:
        monkeypatch.setattr(adapter, "fetch_resolved", lambda *args, **kwargs: [])
        monkeypatch.setattr(adapter, "fetch_open", lambda *args, **kwargs: [])

    def unavailable(*args, **kwargs):
        raise OSError("unavailable")

    monkeypatch.setattr(build.kalshi, "fetch_resolved", unavailable)
    monkeypatch.setattr(build, "push_private", lambda *args: pytest.fail("Partial dataset uploaded"))
    with pytest.raises(RuntimeError, match="incomplete"):
        build.main(str(tmp_path), date(2025, 6, 1), date(2026, 12, 17), push=True)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["failures"] == [{"source": "kalshi", "mode": "resolved", "error_type": "OSError"}]
    assert report["status"] == "incomplete"


def test_builder_honors_explicit_as_of(questions, monkeypatch, tmp_path):
    rows = [
        replace(
            questions[0],
            id=f"future{category}",
            title=f"future{category}",
            category=category,
            source="polymarket",
            volume=1000,
        )
        for category in ["politics", "economy", "science", "sports"]
    ]
    for adapter in [build.polymarket, build.kalshi, build.manifold, build.metaculus]:
        monkeypatch.setattr(adapter, "fetch_resolved", lambda *args, **kwargs: [])
        monkeypatch.setattr(adapter, "fetch_open", lambda *args, **kwargs: [])
    monkeypatch.setattr(build.polymarket, "fetch_resolved", lambda *args, **kwargs: rows)
    build.main(str(tmp_path), date(2025, 6, 1), date(2026, 12, 17), as_of=date(2026, 1, 1))
    assert json.loads((tmp_path / "report.json").read_text())["retained"] == 0


def test_private_push_uploads_only_named_artifacts(monkeypatch, tmp_path):
    calls = []

    class FakeApi:
        def __init__(self, token):
            pass

        def create_repo(self, **kwargs):
            assert kwargs["private"] is True

        def repo_info(self, *args, **kwargs):
            return SimpleNamespace(private=True)

        def upload_folder(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setenv("HF_TOKEN", "fixture-token")
    monkeypatch.setenv("HF_USER", "fixture-user")
    monkeypatch.setattr(build, "HfApi", FakeApi)
    build.push_private(tmp_path)
    assert set(calls[0]["allow_patterns"]) == {"train.jsonl", "val.jsonl", "test.jsonl", "fresh.jsonl", "report.json"}


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("us-politics", "politics"),
        ("elections", "politics"),
        ("Economics", "economy"),
        ("crypto-prices", "finance"),
        ("football", "sports"),
        ("artificial-intelligence", "technology"),
        ("climate-science", "science"),
        ("unknown", "other"),
        ("random-community", "other"),
    ],
)
def test_category_taxonomy_prevents_subcategory_cap_evasion(category, expected):
    assert build.normalize_category(category) == expected


def test_builder_fetches_only_requested_sources_with_the_volume_floor(monkeypatch, tmp_path):
    floors = []

    def record(*args, min_volume):
        floors.append(min_volume)
        return []

    for adapter in [build.kalshi, build.manifold, build.metaculus]:
        monkeypatch.setattr(adapter, "fetch_resolved", lambda *args, **kwargs: pytest.fail("Unrequested source"))
        monkeypatch.setattr(adapter, "fetch_open", lambda *args, **kwargs: pytest.fail("Unrequested source"))
    monkeypatch.setattr(build.polymarket, "fetch_resolved", record)
    monkeypatch.setattr(build.polymarket, "fetch_open", record)
    build.main(str(tmp_path), date(2025, 6, 1), date(2026, 12, 17), min_volume=5000, sources=("polymarket",))
    report = json.loads((tmp_path / "report.json").read_text())
    assert floors == [5000, 5000]
    assert report["requested_sources"] == ["polymarket"]
    assert report["sources"] == {"polymarket": {"resolved": 0, "open": 0}}


def _early(q, scheduled, outcome=1):
    return replace(
        q,
        open_date=date(2026, 6, 1),
        forecast_date=date(2026, 8, 1),
        close_date=date(2026, 10, 15),
        resolve_date=date(2026, 10, 15),
        outcome=outcome,
        scheduled_close_date=scheduled,
    )


def test_build_question_records_the_scheduled_close():
    fields = {
        "source": "x",
        "market_id": "1",
        "title": "Question?",
        "criteria": "",
        "opened": "2026-01-01",
        "closed": "2026-03-01",
        "resolved": "2026-03-01",
        "outcome": 1,
        "history": [(datetime(2026, 1, 2, tzinfo=UTC), 0.4)],
        "volume": 100,
        "category": "science",
        "url": "https://example.com",
    }
    early = build_question(**fields, scheduled="2026-12-31")
    assert (early.close_date, early.scheduled_close_date) == (date(2026, 3, 1), date(2026, 12, 31))
    assert build_question(**fields).scheduled_close_date == date(2026, 3, 1)
    # A schedule before the close is not a schedule: the close stands.
    assert build_question(**fields, scheduled="2026-02-01").scheduled_close_date == date(2026, 3, 1)


def test_early_resolution_scheduled_past_the_horizon_is_dropped(questions):
    horizon = date(2026, 12, 1)
    inside, outside = _early(questions[0], date(2026, 11, 30)), _early(questions[0], date(2027, 3, 31))
    unknown = _early(questions[0], None)
    kept = prepare_questions(
        [
            replace(inside, id="x:in", title="Will the bridge reopen?"),
            replace(outside, id="x:out", title="Will the comet be visible?"),
            replace(unknown, id="x:unknown", title="Will the museum expand?"),
        ],
        min_volume=0,
        category_cap=False,
        as_of=date(2026, 12, 2),
        horizon=horizon,
    )
    assert {q.id for q in kept} == {"x:in", "x:unknown"}
    # Without a horizon nothing is dropped, and an open market is never judged against one.
    assert len(prepare_questions([outside], min_volume=0, category_cap=False, as_of=date(2026, 12, 2))) == 1
    assert not build.resolves_past_horizon(replace(outside, outcome=None), horizon)


def test_reschedule_fills_schedules_and_drops_past_the_horizon(questions):
    base = replace(_early(questions[0], None), source="polymarket")
    rows = [replace(base, id=f"polymarket:{n}") for n in ("early-in", "early-out", "on-time", "missing")]
    ends = {
        "polymarket:early-in": date(2026, 11, 30),
        "polymarket:early-out": date(2027, 3, 31),
        "polymarket:on-time": date(2026, 10, 14),  # the stored close wins over an earlier schedule
        "polymarket:missing": None,
    }
    kept, counts = reschedule(rows, date(2026, 12, 1), fetch_end=lambda q: ends[q.id])
    assert {q.id: q.scheduled_close_date for q in kept} == {
        "polymarket:early-in": date(2026, 11, 30),
        "polymarket:on-time": date(2026, 10, 15),
        "polymarket:missing": None,
    }
    assert counts == {"n": 4, "unscheduled": 1, "early": 2, "dropped_past_horizon": 1, "kept": 3}
    assert all(q.forecast_date == base.forecast_date for q in kept)
