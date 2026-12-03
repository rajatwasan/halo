import json
from dataclasses import replace
from pathlib import Path

import pytest

from forecaster.metrics import ece
from forecaster.schema import Trajectory, write_jsonl
from forecaster.space.app import (
    build_app,
    fresh_leaderboard,
    load_dashboard,
    reliability_bins,
    render_reliability,
    results_rows,
)

FIXTURES = Path(__file__).parents[2] / "space" / "fixtures"


def test_app_loads_with_fixture_results():
    dashboard = load_dashboard(FIXTURES / "results", FIXTURES / "fresh")
    assert {run.summary["config"]["model"] for run in dashboard.runs} == {
        "google/gemma-4-26B-A4B-it",
        "fixture/forecaster-sft",
        "fixture/forecaster-rl",
    }
    rows = results_rows(dashboard)
    assert {row[0] for row in rows} == {"Base", "SFT", "RL", "Market"}
    assert len([row for row in rows if row[0] == "Market"]) == 3
    app = build_app(dashboard)
    config = app.get_config_file()
    assert {"Results", "Reliability", "Trajectories", "Fresh markets", "Writeup"} <= {
        component["props"].get("label") for component in config["components"]
    }
    assert any(component["type"] == "json" for component in config["components"])
    assert "fixture" in json.dumps(config).lower()
    app.close()


@pytest.mark.parametrize("bins", [1, 5, 10, 20])
def test_reliability_bins_match_metrics_ece(bins):
    ps = [0.0, 0.01, 0.1, 0.19, 0.2, 0.5, 0.9, 0.99, 1.0]
    ys = [0, 1, 0, 1, 0, 1, 1, 0, 1]
    buckets = reliability_bins(ps, ys, bins)
    assert len(buckets) == bins
    assert sum(b["count"] for b in buckets) == len(ps)
    reconstructed = sum(
        b["count"] / len(ps) * abs(b["mean_probability"] - b["frequency"]) for b in buckets if b["count"]
    )
    assert reconstructed == pytest.approx(ece(ps, ys, bins))
    assert buckets[-1]["count"] >= 1


def test_reliability_boundary_and_empty_bins():
    buckets = reliability_bins([0, 0.1, 1], [0, 1, 1])
    assert [b["count"] for b in buckets] == [1, 1, 0, 0, 0, 0, 0, 0, 0, 1]
    assert buckets[2]["mean_probability"] is None
    assert buckets[2]["frequency"] is None
    assert all(b["count"] == 0 for b in reliability_bins([], []))


@pytest.mark.parametrize(
    "ps,ys,bins", [([0.2], [], 10), ([float("nan")], [1], 10), ([1.3], [1], 10), ([0.2], [2], 10), ([], [], 0)]
)
def test_reliability_rejects_invalid_inputs(ps, ys, bins):
    with pytest.raises(ValueError):
        reliability_bins(ps, ys, bins)


def test_real_results_do_not_fall_back_to_fixtures(tmp_path):
    dashboard = load_dashboard(tmp_path / "results", tmp_path / "fresh")
    assert dashboard.runs == [] and dashboard.fresh == []
    assert results_rows(dashboard) == []
    app = build_app(dashboard)
    assert "No evaluation results" in json.dumps(app.get_config_file())
    app.close()


def test_loader_uses_ws4_summary_and_keeps_invalid_trajectories(tmp_path):
    run = tmp_path / "results" / "arbitrary-slug"
    run.mkdir(parents=True)
    summary = {
        "config": {"model": "team/forecaster-rl", "seeds": [7]},
        "n_questions": 3,
        "n_empty_corpus": 2,
        "overall": {"mean": {"brier": 0.04, "brier_strict": 0.145, "market_brier": 0.09}, "std": {"brier": 0.01}},
    }
    (run / "summary.json").write_text(json.dumps(summary))
    trajectory = Trajectory(
        "q",
        "team/forecaster-rl",
        7,
        [{"role": "assistant", "content": "x", "reasoning_content": "why", "tool_calls": []}],
        0.8,
        1,
        0.04,
        2,
        "answer",
    )
    write_jsonl(
        run / "trajectories_seed7.jsonl", [trajectory, replace(trajectory, probability=None, finish="format_error")]
    )
    dashboard = load_dashboard(tmp_path / "results", tmp_path / "fresh")
    assert dashboard.runs[0].summary == summary
    assert dashboard.runs[0].trajectories[1].probability is None
    assert dashboard.runs[0].trajectories[0].messages[0]["reasoning_content"] == "why"
    rows = results_rows(dashboard)
    assert rows[0][0] == "RL" and rows[0][3] == 3 and rows[0][4] == 2
    assert rows[1][0] == "Market" and rows[1][5] == 0.09
    assert "0.800" in render_reliability(dashboard.runs[0], 7)


def test_reliability_plot_filters_unresolved_and_clamps_scored_values(tmp_path):
    run = load_dashboard(FIXTURES / "results", FIXTURES / "fresh").runs[0]
    t = run.trajectories[0]
    run.trajectories = [
        replace(t, seed=4, probability=0, outcome=0),
        replace(t, seed=4, probability=None),
        replace(t, seed=4, probability=0.8, outcome=None),
    ]
    svg = render_reliability(run, 4)
    assert "0.010" in svg and "n=1" in svg
    assert "No valid resolved forecasts" in render_reliability(run, 99)


def test_fresh_reads_json_and_ws4_ledger_without_raw_market_payloads(tmp_path):
    record = {
        "question_id": "q",
        "title": "Question",
        "model": "m",
        "forecast_time": "2026-12-03T01:00:00+00:00",
        "probability": 0.8,
        "finish": "answer",
        "market_prob": 0.6,
        "seed": 0,
    }
    (tmp_path / "forecasts.jsonl").write_text(json.dumps(record) + "\n")
    (tmp_path / "resolved.json").write_text(json.dumps({**record, "question_id": "r", "outcome": 1}))
    nested = tmp_path / "q" / "snapshot"
    nested.mkdir(parents=True)
    (nested / "market.json").write_text(json.dumps({"probability": 0.99}))
    dashboard = load_dashboard(tmp_path / "missing-results", tmp_path)
    assert len(dashboard.fresh) == 2
    rows = fresh_leaderboard(dashboard.fresh)
    assert rows == [["m", 2, 1, 1, pytest.approx(0.04), pytest.approx(0.04), pytest.approx(0.16)]]


def test_fresh_unresolved_invalid_and_duplicates_are_counted_explicitly():
    records = [
        {"model": "m", "probability": 0.8, "outcome": None},
        {"model": "m", "probability": None, "outcome": 1},
        {"model": "m", "probability": 0.8, "outcome": 1},
        {"model": "m", "probability": 0.8, "outcome": 1},
    ]
    assert fresh_leaderboard(records) == [["m", 4, 3, 2, pytest.approx(0.04), pytest.approx(0.11), None]]
