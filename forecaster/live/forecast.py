"""Forecast one open market live: build its corpus through Firecrawl with today as the cutoff, run the agent, and
freeze the question, corpus, market payload and trajectory under ``<out>/<question>/<UTC time>/``.

Every forecast is also appended to ``<out>/forecasts.jsonl`` so fresh items can be scored once they resolve.
"""

import argparse
import json
import logging
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from forecaster.agent.endpoint import ChatEndpoint
from forecaster.agent.loop import run_episode
from forecaster.data.corpus.audit import Auditor, QueryClient
from forecaster.data.corpus.firecrawl import FirecrawlProvider
from forecaster.live.markets import fetch_open_question
from forecaster.retrieval import CorpusIndex
from forecaster.schema import Doc, Question, Trajectory, write_jsonl

logger = logging.getLogger(__name__)

DEFAULT_QUERIES = 4
DEFAULT_MAX_DOCS = 20


def build_live_corpus(question: Question, n_queries: int, max_docs: int) -> list[Doc]:
    """Generate queries, collect dated Firecrawl docs before ``question.forecast_date`` and drop audit-flagged ones.

    Reads ``NEBIUS_BASE_URL``, ``NEBIUS_API_KEY``, ``QUERY_MODEL`` and ``FIRECRAWL_API_KEY`` from the environment.
    """
    queries_client = QueryClient.from_env()
    queries = queries_client.generate_queries(question, n_queries)
    docs = list(FirecrawlProvider.from_env().fetch(question, queries, max_docs=max_docs))
    return Auditor(client=queries_client).filter(question, docs)


def forecast_question(
    q: Question, market: dict, docs: list[Doc], client, model: str, seed: int, out: str, now: datetime
) -> Trajectory:
    """Run the agent on ``q`` over ``docs`` and write the frozen snapshot plus a ledger line; returns the trajectory.

    The snapshot keeps every collected doc: replaying it through ``CorpusIndex`` applies the same date guard.
    """
    relative = Path(q.id.replace(":", "_").replace("/", "_")) / now.strftime("%Y%m%dT%H%M%SZ")
    snapshot = Path(out) / relative
    # Claimed before the paid run, so a clash fails before it rather than losing its result.
    snapshot.mkdir(parents=True, exist_ok=False)
    index = CorpusIndex(docs, cutoff=q.forecast_date)
    traj = run_episode(client, model, q, index, seed)
    write_jsonl(snapshot / "question.jsonl", [q])
    write_jsonl(snapshot / "corpus.jsonl", docs)
    write_jsonl(snapshot / "trajectory.jsonl", [traj])
    (snapshot / "market.json").write_text(json.dumps(market, indent=2) + "\n", encoding="utf-8")
    record = {
        "question_id": q.id,
        "url": q.url,
        "title": q.title,
        "forecast_date": q.forecast_date.isoformat(),
        "forecast_time": now.isoformat(),
        "close_date": q.close_date.isoformat(),
        "model": model,
        "seed": seed,
        "probability": traj.probability,
        "finish": traj.finish,
        "n_docs": len(index),
        "market_prob": q.market_prob,
        "snapshot": relative.as_posix(),
    }
    with open(Path(out) / "forecasts.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return traj


def main(
    question_url: str,
    model: str,
    base_url: str,
    out: str = "fresh/",
    seed: int = 0,
    n_queries: int = DEFAULT_QUERIES,
    max_docs: int = DEFAULT_MAX_DOCS,
    api_key_env: str | None = None,
    client=None,
    collect: Callable[[Question, int, int], list[Doc]] = build_live_corpus,
    now: datetime | None = None,
) -> Trajectory:
    """Forecast the market at ``question_url`` as of today (UTC) and freeze the evidence under ``out``."""
    now = now or datetime.now(UTC)
    q, market = fetch_open_question(question_url, now.date())
    docs = collect(q, n_queries, max_docs)
    logger.info("%s: %d docs collected before %s", q.id, len(docs), q.forecast_date)
    if client is None:
        client = ChatEndpoint(base_url, api_key=os.environ[api_key_env] if api_key_env else None)
    return forecast_question(q, market, docs, client, model, seed, out, now)


def cli(argv: list[str] | None = None) -> Trajectory:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--question-url", required=True, help="A Polymarket or Kalshi market (or one-market event) url."
    )
    parser.add_argument("--model", required=True, help="Model name the endpoint serves.")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible base url, e.g. http://localhost:8000/v1")
    parser.add_argument("--api-key-env", default=None, help="Env var holding the endpoint's API key, if it needs one.")
    parser.add_argument("--out", default="fresh/")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-queries", type=int, default=DEFAULT_QUERIES)
    parser.add_argument("--max-docs", type=int, default=DEFAULT_MAX_DOCS)
    return main(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    traj = cli()
    logger.info(
        "Forecast %s: p=%s (%s, %d tool calls)", traj.question_id, traj.probability, traj.finish, traj.n_tool_calls
    )
