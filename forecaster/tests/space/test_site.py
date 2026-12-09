import json
import re
from pathlib import Path

from forecaster.schema import Trajectory, write_jsonl
from forecaster.space.dashboard import load_dashboard
from forecaster.space.site import TABS, build_site, forecast_rows, render_index, render_writeup

FIXTURES = Path(__file__).parents[2] / "space" / "fixtures"
WRITEUP = "---\nsdk: static\n---\n\n# Title\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n<script>alert(1)</script>\n"


def _site_data(page: str) -> dict:
    return json.loads(re.search(r'<script type="application/json" id="site-data">(.*?)</script>', page, re.S)[1])


def test_writeup_drops_front_matter_renders_tables_and_escapes_raw_html():
    rendered = render_writeup(WRITEUP)
    assert "sdk: static" not in rendered
    assert "<table>" in rendered and "<td>2</td>" in rendered
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered


def test_index_holds_every_tab_table_and_plot_of_the_dashboard():
    dashboard = load_dashboard(FIXTURES / "results", FIXTURES / "fresh")
    page = render_index(dashboard, WRITEUP)
    for name in TABS:
        assert f'<button type="button" data-tab="{name}">' in page and f'<section data-tab="{name}" hidden>' in page
    for run in dashboard.runs:
        assert run.slug in page and run.summary["config"]["model"] in page
    runs = _site_data(page)["runs"]
    assert [r["slug"] for r in runs] == [run.slug for run in dashboard.runs]
    for r, run in zip(runs, dashboard.runs, strict=True):
        assert r["seeds"] == sorted({t.seed for t in run.trajectories})
        assert all("<svg" in r["plots"][str(seed)] for seed in r["seeds"])
    for record in dashboard.fresh:
        assert record["question_id"] in page


def test_index_keeps_hostile_artifact_text_out_of_the_markup(tmp_path):
    hostile = "</script><img src=x onerror=alert(1)>"
    run = tmp_path / "results" / "run"
    run.mkdir(parents=True)
    summary = {"config": {"model": hostile}, "overall": {"mean": {"brier": 0.2}}, "note": hostile}
    (run / "summary.json").write_text(json.dumps(summary))
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (fresh / "forecasts.jsonl").write_text(json.dumps({"question_id": "q", "model": hostile, "title": hostile}))
    page = render_index(load_dashboard(tmp_path / "results", fresh), "text")
    assert hostile not in page and "<img" not in page
    assert page.count("</script>") == 2


def test_forecast_rows_sort_by_close_date_and_keep_pending_outcomes_blank():
    records = [
        {"question_id": "b", "title": "Later", "close_date": "2026-12-12", "probability": 0.4, "market_prob": 0.5},
        {"question_id": "a", "close_date": "2026-12-09", "model_probability": 0.2, "probability": 0.1, "outcome": 1},
    ]
    assert forecast_rows(records) == [
        ["a", "2026-12-09", 0.2, 0.1, None, None, 1],
        ["Later", "2026-12-12", None, 0.4, 0.5, None, None],
    ]


def test_build_site_copies_trajectories_where_the_page_fetches_them(tmp_path):
    results = tmp_path / "results"
    (results / "run").mkdir(parents=True)
    (results / "run" / "summary.json").write_text(json.dumps({"config": {"model": "m"}, "overall": {"mean": {}}}))
    trajectory = Trajectory(
        "q", "m", 3, [{"role": "user", "content": "Question: Will it rain?"}], 0.3, 1, 0.49, 0, "answer"
    )
    write_jsonl(results / "run" / "trajectories_seed3.jsonl", [trajectory])
    writeup = tmp_path / "README.md"
    writeup.write_text(WRITEUP)
    site = build_site(tmp_path / "site", results, tmp_path / "fresh", writeup)
    assert _site_data((site / "index.html").read_text())["runs"][0]["seeds"] == [3]
    copied = site / "results" / "run" / "trajectories_seed3.jsonl"
    assert copied.read_text() == (results / "run" / "trajectories_seed3.jsonl").read_text()
    assert (
        "results/${run.slug}/trajectories_seed${run.seeds[traceSeed.value]}.jsonl" in (site / "index.html").read_text()
    )
