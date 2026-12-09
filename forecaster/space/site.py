"""Build the Space as a static site: one ``index.html`` holding the writeup, the result tables, the reliability
plots and the fresh forecasts, with each run's trajectory files beside it for the page to fetch on demand.
"""

import argparse
import html
import json
import logging
import shutil
from pathlib import Path

from markdown_it import MarkdownIt

from forecaster.space.dashboard import (
    APP_DIR,
    FRESH_HEADERS,
    RESULT_HEADERS,
    Dashboard,
    fresh_leaderboard,
    load_dashboard,
    render_reliability,
    results_rows,
)

logger = logging.getLogger(__name__)

FORECAST_HEADERS = ("Market", "Closes", "Model alone", "Final forecast", "Market price", "Docs", "Outcome")
TABS = ("Writeup", "Results", "Reliability", "Trajectories", "Fresh markets")
RESULTS_NOTE = (
    "Lower Brier is better. Brier uses valid resolved answers; strict Brier scores invalid answers at p=0.5. "
    "Metrics are means across seeds; std is the population standard deviation. Market rows cover the corresponding "
    "run's valid answers with known prices, so their samples may differ. A Blend row scores the seed-averaged "
    "forecast mixed with the market price, beside the market on the same questions. Unavailable values stay blank."
)
RELIABILITY_NOTE = (
    "Each plot uses one seed, ten equal-width bins and valid resolved answers clamped to [0.01, 0.99]. Hover over a "
    "point for its count. Empty bins have no point."
)
TRAJECTORIES_NOTE = (
    "Every message of one forecast: the prompt, the model's reasoning, its tool calls and what the tools returned. "
    "Each read result is cut to 400 characters."
)
FRESH_NOTE = (
    "Forecasts frozen while the market was still open. Ranked by strict Brier on resolved forecasts; pending "
    "outcomes are unscored."
)

STYLE = """
:root { color-scheme: light dark; --fg: #111827; --muted: #5b6472; --bg: #ffffff; --panel: #f4f6f8;
  --line: #d5dae1; --accent: #1d4ed8; }
@media (prefers-color-scheme: dark) { :root { --fg: #e5e7eb; --muted: #9aa4b2; --bg: #0f1218; --panel: #181c24;
  --line: #2c3340; --accent: #7aa2ff; } }
* { box-sizing: border-box; }
body { margin: 0; font: 16px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--fg);
  background: var(--bg); }
header, main { max-width: 1100px; margin: 0 auto; padding: 0 20px; }
header h1 { margin: 28px 0 4px; font-size: 1.7rem; }
header p { margin: 0 0 18px; color: var(--muted); }
nav { display: flex; flex-wrap: wrap; gap: 4px; border-bottom: 1px solid var(--line); }
nav button { font: inherit; color: var(--muted); background: none; border: 0; border-bottom: 3px solid transparent;
  padding: 10px 14px; cursor: pointer; }
nav button[aria-selected="true"] { color: var(--fg); border-bottom-color: var(--accent); font-weight: 600; }
nav button:focus-visible, select:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
section { padding: 22px 0 60px; }
section[hidden] { display: none; }
.note { color: var(--muted); max-width: 75ch; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-size: 0.9rem; margin: 14px 0; }
th, td { border: 1px solid var(--line); padding: 6px 10px; text-align: left; vertical-align: top; }
th { background: var(--panel); white-space: nowrap; }
td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
select { font: inherit; color: var(--fg); background: var(--bg); border: 1px solid var(--line); border-radius: 6px;
  padding: 6px 8px; max-width: 100%; }
label { display: inline-flex; flex-direction: column; gap: 4px; margin: 0 14px 14px 0; font-size: 0.85rem;
  color: var(--muted); }
pre { background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 12px; overflow-x: auto;
  white-space: pre-wrap; overflow-wrap: anywhere; font-size: 0.85rem; margin: 6px 0; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.9em; }
details { margin: 14px 0; }
summary { cursor: pointer; color: var(--muted); }
a { color: var(--accent); }
.writeup { max-width: 80ch; }
.writeup h1 { display: none; }
.writeup table { display: block; overflow-x: auto; }
.message { border-left: 3px solid var(--line); padding: 2px 0 2px 14px; margin: 16px 0; }
.message.assistant { border-left-color: var(--accent); }
.message h4 { margin: 0 0 4px; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em;
  color: var(--muted); }
.verdict { background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 10px 14px; }
svg { max-width: 100%; height: auto; }
"""

SCRIPT = """
const data = JSON.parse(document.getElementById("site-data").textContent);
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
const fill = (select, items, label) => {
  select.replaceChildren(...items.map((item, i) => {
    const option = el("option", label(item));
    option.value = i;
    return option;
  }));
};

const tabs = [...document.querySelectorAll("nav button")];
const show = (name) => {
  tabs.forEach((tab) => tab.setAttribute("aria-selected", String(tab.dataset.tab === name)));
  document.querySelectorAll("main > section").forEach((s) => { s.hidden = s.dataset.tab !== name; });
};
tabs.forEach((tab) => tab.addEventListener("click", () => {
  show(tab.dataset.tab);
  history.replaceState(null, "", "#" + tab.dataset.tab);
}));
const wanted = decodeURIComponent(location.hash.slice(1));
show(tabs.some((tab) => tab.dataset.tab === wanted) ? wanted : tabs[0].dataset.tab);

const plotRun = document.getElementById("plot-run");
const plotSeed = document.getElementById("plot-seed");
const plot = document.getElementById("plot");
const drawPlot = () => {
  const run = data.runs[plotRun.value];
  // Built by the site generator from numbers only, so it is safe to insert as markup.
  plot.innerHTML = run ? run.plots[run.seeds[plotSeed.value]] || "" : "";
};
const pickPlotRun = () => {
  const run = data.runs[plotRun.value];
  fill(plotSeed, run ? run.seeds : [], (seed) => "Seed " + seed);
  drawPlot();
};
fill(plotRun, data.runs, (run) => run.slug);
plotRun.addEventListener("change", pickPlotRun);
plotSeed.addEventListener("change", drawPlot);
pickPlotRun();

const traceRun = document.getElementById("trace-run");
const traceSeed = document.getElementById("trace-seed");
const traceQuestion = document.getElementById("trace-question");
const trace = document.getElementById("trace");
const loaded = new Map();
let rows = [];
const questionOf = (t) => {
  const user = t.messages.find((m) => m.role === "user");
  const match = user && /Question: (.*)/.exec(user.content || "");
  return match ? match[1] : t.question_id;
};
const drawTrace = () => {
  const t = rows[traceQuestion.value];
  if (!t) { trace.replaceChildren(el("p", "No trajectory to show.", "note")); return; }
  const answer = t.probability === null ? "no parsed answer" : "p = " + t.probability;
  const outcome = t.outcome === null ? "unresolved" : "outcome " + t.outcome;
  const nodes = [el("p", `${t.question_id}: ${answer}, ${outcome}, ${t.n_tool_calls} tool calls, finish "${t.finish}"`,
    "verdict")];
  for (const m of t.messages) {
    const box = el("div", undefined, "message " + m.role);
    box.append(el("h4", m.role === "tool" ? "tool result: " + (m.name || "") : m.role));
    if (m.reasoning_content) {
      const details = el("details");
      details.append(el("summary", "Reasoning"), el("pre", m.reasoning_content));
      box.append(details);
    }
    if (m.content) box.append(el("pre", m.content));
    for (const call of m.tool_calls || []) {
      box.append(el("pre", `${call.function.name}(${call.function.arguments})`));
    }
    nodes.push(box);
  }
  trace.replaceChildren(...nodes);
};
const loadTraces = async () => {
  const run = data.runs[traceRun.value];
  if (!run || !run.seeds.length) { rows = []; fill(traceQuestion, [], String); drawTrace(); return; }
  const path = `results/${run.slug}/trajectories_seed${run.seeds[traceSeed.value]}.jsonl`;
  trace.replaceChildren(el("p", "Loading " + path + " ...", "note"));
  try {
    if (!loaded.has(path)) {
      const response = await fetch(path);
      if (!response.ok) throw new Error("HTTP " + response.status);
      loaded.set(path, (await response.text()).split("\\n").filter(Boolean).map((line) => JSON.parse(line)));
    }
    rows = loaded.get(path);
  } catch (error) {
    rows = [];
    fill(traceQuestion, [], String);
    trace.replaceChildren(el("p", `Could not load ${path}: ${error.message}`, "note"));
    return;
  }
  fill(traceQuestion, rows, (t) => questionOf(t).slice(0, 110));
  drawTrace();
};
const pickTraceRun = () => {
  const run = data.runs[traceRun.value];
  fill(traceSeed, run ? run.seeds : [], (seed) => "Seed " + seed);
  loadTraces();
};
fill(traceRun, data.runs, (run) => run.slug);
traceRun.addEventListener("change", pickTraceRun);
traceSeed.addEventListener("change", loadTraces);
traceQuestion.addEventListener("change", drawTrace);
let tracesStarted = false;
const startTraces = () => { if (!tracesStarted) { tracesStarted = true; pickTraceRun(); } };
document.querySelector('nav button[data-tab="Trajectories"]').addEventListener("click", startTraces);
if (wanted === "Trajectories") startTraces();
"""


def _cell(value) -> str:
    if value is None:
        return "<td></td>"
    if isinstance(value, float):
        return f'<td class="num">{value:.4f}</td>'
    if isinstance(value, int):
        return f'<td class="num">{value}</td>'
    return f"<td>{html.escape(str(value))}</td>"


def _table(headers, rows) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(_cell(v) for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _json_block(label: str, value) -> str:
    text = html.escape(json.dumps(value, indent=2, ensure_ascii=False))
    return f"<details><summary>{html.escape(label)}</summary><pre>{text}</pre></details>"


def forecast_rows(records: list[dict]) -> list[list]:
    """One row per frozen forecast in ``FORECAST_HEADERS`` order, soonest close first."""
    return [
        [
            r.get("title") or r["question_id"],
            r.get("close_date"),
            r.get("model_probability"),
            r.get("probability"),
            r.get("market_prob"),
            r.get("n_docs"),
            r.get("outcome"),
        ]
        for r in sorted(records, key=lambda r: (r.get("close_date") or "", r["question_id"]))
    ]


def render_writeup(markdown: str) -> str:
    """The writeup as HTML, without the Space's front matter; raw HTML in the source is escaped, not passed through."""
    body = markdown.split("---", 2)[-1] if markdown.startswith("---\n") else markdown
    return MarkdownIt("commonmark", {"html": False}).enable("table").render(body)


def render_index(dashboard: Dashboard, writeup: str) -> str:
    """The whole page; trajectories are left to ``results/<slug>/trajectories_seed<n>.jsonl`` beside it."""
    runs = []
    for run in dashboard.runs:
        seeds = sorted({t.seed for t in run.trajectories})
        runs.append({"slug": run.slug, "seeds": seeds, "plots": {s: render_reliability(run, s) for s in seeds}})
    # "</" would close the script element early.
    data = json.dumps({"runs": runs}).replace("</", "<\\/")
    picker = '<label>{label}<select id="{id}"></select></label>'
    sections = {
        "Writeup": f'<div class="writeup">{render_writeup(writeup)}</div>',
        "Results": (
            f'<p class="note">{html.escape(RESULTS_NOTE)}</p>'
            + (_table(RESULT_HEADERS, results_rows(dashboard)) if dashboard.runs else "<p>No evaluation results.</p>")
            + _json_block("Full summaries and breakdowns", {run.slug: run.summary for run in dashboard.runs})
        ),
        "Reliability": (
            f'<p class="note">{html.escape(RELIABILITY_NOTE)}</p>'
            + picker.format(label="Evaluation run", id="plot-run")
            + picker.format(label="Seed", id="plot-seed")
            + '<div id="plot"></div>'
        ),
        "Trajectories": (
            f'<p class="note">{html.escape(TRAJECTORIES_NOTE)}</p>'
            + picker.format(label="Evaluation run", id="trace-run")
            + picker.format(label="Seed", id="trace-seed")
            + picker.format(label="Question", id="trace-question")
            + '<div id="trace"></div>'
        ),
        "Fresh markets": (
            f'<p class="note">{html.escape(FRESH_NOTE)}</p>'
            + _table(FRESH_HEADERS, fresh_leaderboard(dashboard.fresh))
            + _table(FORECAST_HEADERS, forecast_rows(dashboard.fresh))
            + _json_block("Frozen forecast records", dashboard.fresh)
        ),
    }
    nav = "".join(f'<button type="button" data-tab="{name}">{name}</button>' for name in TABS)
    body = "".join(f'<section data-tab="{name}" hidden>{sections[name]}</section>' for name in TABS)
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Agentic forecaster</title><style>{STYLE}</style></head><body>"
        "<header><h1>Agentic forecaster</h1>"
        "<p>Search, calibration and frozen forecasts for the White Circle Halo Competition.</p>"
        f"<nav>{nav}</nav></header><main>{body}</main>"
        f'<script type="application/json" id="site-data">{data}</script><script>{SCRIPT}</script></body></html>\n'
    )


def build_site(out: str | Path, results: str | Path, fresh: str | Path, writeup: str | Path) -> Path:
    """Write ``index.html`` and each run's trajectory files into the new directory ``out``; raises if it exists."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    page = render_index(load_dashboard(results, fresh), Path(writeup).read_text(encoding="utf-8"))
    (out / "index.html").write_text(page, encoding="utf-8")
    for source in sorted(Path(results).glob("*/trajectories_seed*.jsonl")):
        target = out / "results" / source.parent.name / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return out


def cli(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path, help="New directory to write the site into.")
    parser.add_argument("--results", type=Path, default=APP_DIR / "results", help="Exported eval runs.")
    parser.add_argument("--fresh", type=Path, default=APP_DIR / "fresh", help="Frozen fresh forecasts.")
    parser.add_argument("--writeup", type=Path, default=APP_DIR / "README.md")
    return build_site(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("Static site: %s", cli())
