"""Read-only Gradio dashboard for cached evaluation runs and frozen fresh forecasts."""

import json
import math
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, get_args

import gradio as gr

from forecaster.metrics import brier, clamp
from forecaster.schema import Trajectory, read_jsonl

APP_DIR = Path(__file__).resolve().parent
BASE_MODEL = "google/gemma-4-26B-A4B-it"
RESULT_HEADERS = (
    "Role",
    "Model / matched run",
    "Status",
    "Questions",
    "Empty corpora",
    "Brier",
    "Brier strict",
    "Brier std",
    "Log loss",
    "ECE",
    "Format failure rate",
    "Mean tool calls",
)
Role = Literal["Base", "SFT", "RL", "Other"]
FRESH_HEADERS = ("Model", "Forecasts", "Resolved", "Valid resolved", "Brier", "Brier strict", "Matched market Brier")


@dataclass
class ResultRun:
    slug: str
    summary: dict
    trajectories: list[Trajectory]
    blend: dict | None = None


@dataclass
class Dashboard:
    runs: list[ResultRun]
    fresh: list[dict]


def reliability_bins(ps: list[float], ys: list[int], bins: int = 10) -> list[dict]:
    """Equal-width bins matching metrics.ece; empty bins have null means. Invalid inputs raise ValueError."""
    if bins < 1 or len(ps) != len(ys):
        raise ValueError("Use a positive bin count and equal probability/outcome lengths.")
    buckets = [[] for _ in range(bins)]
    for p, y in zip(ps, ys, strict=True):
        if not math.isfinite(p) or not 0 <= p <= 1 or y not in (0, 1):
            raise ValueError("Reliability needs finite probabilities in [0, 1] and binary outcomes.")
        buckets[min(int(p * bins), bins - 1)].append((p, y))
    return [
        {
            "lower": i / bins,
            "upper": (i + 1) / bins,
            "count": len(bucket),
            "mean_probability": sum(p for p, _ in bucket) / len(bucket) if bucket else None,
            "frequency": sum(y for _, y in bucket) / len(bucket) if bucket else None,
        }
        for i, bucket in enumerate(buckets)
    ]


def load_dashboard(results: str | Path, fresh: str | Path) -> Dashboard:
    """Load WS4 artifacts. Missing directories are empty; malformed artifacts raise instead of showing demo data."""
    runs = []
    for path in sorted(Path(results).glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if "model" not in summary.get("config", {}) or "mean" not in summary.get("overall", {}):
            raise ValueError(f"{path}: expected WS4 config.model and overall.mean.")
        trajectories = [
            t
            for trajectory_path in sorted(path.parent.glob("trajectories_seed*.jsonl"))
            for t in read_jsonl(trajectory_path, Trajectory)
        ]
        blend_path = path.parent / "blend.json"
        blend = json.loads(blend_path.read_text(encoding="utf-8")) if blend_path.exists() else None
        runs.append(ResultRun(path.parent.name, summary, trajectories, blend))
    records = []
    ledger = Path(fresh) / "forecasts.jsonl"
    if ledger.exists():
        records.extend(json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip())
    for path in sorted(Path(fresh).glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        records.extend(payload if isinstance(payload, list) else [payload])
    for record in records:
        if not isinstance(record, dict) or not record.get("question_id") or not record.get("model"):
            raise ValueError("Fresh artifacts must contain forecast records with question_id and model.")
        for field in ("probability", "market_prob"):
            p = record.get(field)
            if p is not None and (type(p) not in (float, int) or not math.isfinite(p) or not 0 <= p <= 1):
                raise ValueError(f"Fresh {field} must be null or a finite value in [0, 1].")
        y = record.get("outcome")
        if y is not None and y not in (0, 1):
            raise ValueError("Fresh outcomes must be null or binary values.")
    return Dashboard(runs, records)


def _role(config: dict) -> Role:
    """The run's exported ``role`` when it carries one, else read from its model name."""
    model = config["model"]
    if config.get("role") in get_args(Role):
        return config["role"]
    if model == BASE_MODEL:
        return "Base"
    if model.lower().endswith("forecaster-sft"):
        return "SFT"
    if model.lower().endswith("forecaster-rl"):
        return "RL"
    return "Other"


def results_rows(dashboard: Dashboard) -> list[list]:
    rows = []
    for run in dashboard.runs:
        summary = run.summary
        mean, std = summary["overall"]["mean"], summary["overall"].get("std", {})
        model = summary["config"]["model"]
        status = "Synthetic fixture" if summary["config"].get("fixture") else "Evaluation output"
        rows.append(
            [
                _role(summary["config"]),
                f"{model} ({run.slug}; {'search' if summary['config'].get('search', True) else 'no-search'})",
                status,
                summary.get("n_questions"),
                summary.get("n_empty_corpus"),
                mean.get("brier"),
                mean.get("brier_strict"),
                std.get("brier"),
                mean.get("log_loss"),
                mean.get("ece"),
                mean.get("format_fail_rate"),
                mean.get("mean_tool_calls"),
            ]
        )
        if mean.get("market_brier") is not None:
            rows.append(
                [
                    "Market",
                    f"Matched to {model} ({run.slug})",
                    status,
                    None,
                    None,
                    mean["market_brier"],
                    None,
                    std.get("market_brier"),
                    None,
                    None,
                    None,
                    None,
                ]
            )
        if run.blend is not None:
            blend_row = [None] * len(RESULT_HEADERS)
            blend_row[:4] = [
                "Blend",
                f"Seed average of {model} at {run.blend['weight']:.0%}, market price for the rest ({run.slug})",
                status,
                run.blend["n"],
            ]
            blend_row[RESULT_HEADERS.index("Brier strict")] = run.blend["blend_brier"]
            market_row = [None] * len(RESULT_HEADERS)
            market_row[:4] = ["Market", f"Every priced question of {run.slug}", status, run.blend["n"]]
            market_row[RESULT_HEADERS.index("Brier strict")] = run.blend["market_brier"]
            rows += [blend_row, market_row]
    return rows


def render_reliability(run: ResultRun, seed: int) -> str:
    valid = [t for t in run.trajectories if t.seed == seed and t.probability is not None and t.outcome is not None]
    if not valid:
        return "<p>No valid resolved forecasts for this seed.</p>"
    buckets = reliability_bins([clamp(t.probability) for t in valid], [t.outcome for t in valid])
    marks = []
    for bucket in buckets:
        if not bucket["count"]:
            continue
        p, frequency, count = bucket["mean_probability"], bucket["frequency"], bucket["count"]
        marks.append(
            f'<circle cx="{60 + 400 * p}" cy="{440 - 400 * frequency}" r="6" fill="#2563eb">'
            f"<title>p={p:.3f}, observed={frequency:.3f}, n={count}</title></circle>"
        )
    return (
        '<svg viewBox="0 0 520 500" role="img" aria-label="Reliability diagram" '
        'xmlns="http://www.w3.org/2000/svg" style="max-width:600px;background:white;color:#111827">'
        '<path d="M60 40V440H460 M60 440L460 40" fill="none" stroke="#64748b"/>'
        '<text x="60" y="465">0</text><text x="450" y="465">1</text>'
        '<text x="35" y="445">0</text><text x="35" y="45">1</text>'
        '<text x="170" y="490">Mean forecast probability</text>'
        '<text transform="translate(18 300) rotate(-90)">Observed frequency</text>'
        f'<text x="60" y="22">Seed {seed}; n={len(valid)} valid resolved forecasts</text>' + "".join(marks) + "</svg>"
    )


def fresh_leaderboard(records: list[dict]) -> list[list]:
    groups = defaultdict(list)
    for record in records:
        groups[record["model"]].append(record)
    rows = []
    for model, forecasts in sorted(groups.items()):
        resolved = [r for r in forecasts if r.get("outcome") is not None]
        valid = [r for r in resolved if r.get("probability") is not None]
        scores = [brier(r["probability"], r["outcome"]) for r in valid]
        strict = [brier(r["probability"] if r.get("probability") is not None else 0.5, r["outcome"]) for r in resolved]
        market = [brier(r["market_prob"], r["outcome"]) for r in valid if r.get("market_prob") is not None]
        rows.append(
            [
                model,
                len(forecasts),
                len(resolved),
                len(valid),
                sum(scores) / len(scores) if scores else None,
                sum(strict) / len(strict) if strict else None,
                sum(market) / len(market) if market else None,
            ]
        )
    return sorted(rows, key=lambda row: (row[5] is None, row[5] if row[5] is not None else 0, row[0]))


def build_app(dashboard: Dashboard | None = None) -> gr.Blocks:
    if dashboard is None:
        # Exported eval runs replace the synthetic fixtures as soon as one is present.
        data = APP_DIR if any((APP_DIR / "results").glob("*/summary.json")) else APP_DIR / "fixtures"
        dashboard = load_dashboard(
            os.environ.get("FORECASTER_RESULTS_DIR", data / "results"),
            os.environ.get("FORECASTER_FRESH_DIR", data / "fresh"),
        )
    run_by_slug = {run.slug: run for run in dashboard.runs}
    choices = list(run_by_slug)
    first = choices[0] if choices else None
    seeds = sorted({t.seed for t in run_by_slug[first].trajectories}) if first else []
    traces = {
        f"{run.slug} | seed={t.seed} | {t.question_id} | {i}": asdict(t)
        for run in dashboard.runs
        for i, t in enumerate(run.trajectories)
    }
    trace_names = list(traces)

    def select_run(slug):
        if slug not in run_by_slug:
            return gr.Dropdown(choices=[], value=None, interactive=False), "<p>Select an evaluation run.</p>"
        run = run_by_slug[slug]
        run_seeds = sorted({t.seed for t in run.trajectories})
        seed = run_seeds[0] if run_seeds else None
        return gr.Dropdown(choices=run_seeds, value=seed, interactive=bool(run_seeds)), render_reliability(run, seed)

    def select_seed(slug, seed):
        if slug not in run_by_slug or seed is None:
            return "<p>Select a run and seed.</p>"
        return render_reliability(run_by_slug[slug], int(seed))

    def select_trace(name):
        return traces.get(name, {})

    with gr.Blocks(title="Agentic forecaster", analytics_enabled=False) as app:
        gr.Markdown(
            "# Agentic forecaster\nSearch, calibration and frozen forecasts for the White Circle Halo Competition."
        )
        if any(run.summary["config"].get("fixture") for run in dashboard.runs):
            gr.Markdown(
                "## Synthetic fixture data\nThese examples demonstrate the interface. They are not measured model results."
            )
        if not dashboard.runs:
            gr.Markdown("No evaluation results are available yet.")
        with gr.Tab("Results"):
            gr.Markdown(
                "Lower Brier is better. Brier uses valid resolved answers; strict Brier scores invalid answers at "
                "p=0.5. Metrics are means across seeds; std is the population standard deviation. "
                "Market rows cover the corresponding run's valid answers with known prices, so their samples may differ. "
                "A Blend row scores the seed-averaged forecast mixed with the market price, beside the market on the same questions. "
                "Unavailable values remain blank. Market log loss and calibration are not provided by WS4."
            )
            gr.Dataframe(headers=list(RESULT_HEADERS), value=results_rows(dashboard), interactive=False)
            gr.JSON(value={run.slug: run.summary for run in dashboard.runs}, label="Full summaries and breakdowns")
        with gr.Tab("Reliability"):
            gr.Markdown(
                "Each plot uses one seed, ten equal-width bins and valid resolved answers clamped to [0.01, 0.99]. Hover over a point for its count. Empty bins have no point."
            )
            run_choice = gr.Dropdown(choices=choices, value=first, label="Evaluation run", interactive=bool(choices))
            seed_choice = gr.Dropdown(
                choices=seeds, value=seeds[0] if seeds else None, label="Seed", interactive=bool(seeds)
            )
            plot = gr.HTML(
                value=render_reliability(run_by_slug[first], seeds[0]) if seeds else "<p>No trajectories.</p>"
            )
            run_choice.change(select_run, run_choice, [seed_choice, plot], api_name=False)
            seed_choice.change(select_seed, [run_choice, seed_choice], plot, api_name=False)
        with gr.Tab("Trajectories"):
            trace_choice = gr.Dropdown(
                choices=trace_names,
                value=trace_names[0] if trace_names else None,
                label="Forecast trace",
                interactive=bool(trace_names),
            )
            trace = gr.JSON(
                value=traces[trace_names[0]] if trace_names else {}, label="Messages, reasoning and tool calls"
            )
            trace_choice.change(select_trace, trace_choice, trace, api_name=False)
        with gr.Tab("Fresh markets"):
            if any(record.get("fixture") for record in dashboard.fresh):
                gr.Markdown("Synthetic fixture forecasts are shown here.")
            gr.Markdown(
                "Ranked by strict Brier on explicitly resolved forecasts. Pending outcomes are unscored. Every frozen forecast counts separately, including repeated questions and seeds; this is a per-forecast view, not a deduplicated event benchmark."
            )
            gr.Dataframe(headers=list(FRESH_HEADERS), value=fresh_leaderboard(dashboard.fresh), interactive=False)
            gr.JSON(value=dashboard.fresh, label="Frozen forecasts and pending outcomes")
        with gr.Tab("Writeup"):
            writeup = (APP_DIR / "README.md").read_text(encoding="utf-8")
            gr.Markdown(writeup.split("---", 2)[-1] if writeup.startswith("---\n") else writeup)
    return app


if __name__ == "__main__":
    build_app().launch(server_name="0.0.0.0", share=False, show_error=False)
