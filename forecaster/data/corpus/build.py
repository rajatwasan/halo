"""Build audited per-question corpora and checkpoint coverage and spending."""

import argparse
import json
import logging
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import requests

from forecaster.data.corpus.audit import Auditor, QueryClient
from forecaster.data.corpus.firecrawl import CreditBudgetExceeded, FirecrawlProvider
from forecaster.data.corpus.gdelt import GdeltProvider
from forecaster.data.corpus.later_dates import has_later_date
from forecaster.data.corpus.tavily import TavilyProvider
from forecaster.schema import Doc, Question, read_jsonl, write_jsonl

logger = logging.getLogger(__name__)
# The agent reads at most READ_MAX_CHARS of a page, and the audit sends whole documents to the model.
MAX_DOC_CHARS = 20_000
PROVIDERS = {"firecrawl": FirecrawlProvider, "gdelt": GdeltProvider, "tavily": TavilyProvider}
# A market's own page, fetched after resolution, states the outcome whatever date it carries.
MARKET_DOMAINS = ("polymarket.com", "kalshi.com", "manifold.markets", "metaculus.com", "predictit.org")


def _is_market_page(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    return any(host == domain or host.endswith("." + domain) for domain in MARKET_DOMAINS)


def _write_checkpoint(path, questions, docs, completed, provider, auditor, status, errors):
    counts = Counter(doc.question_id for doc in docs)
    splits = {}
    for split in sorted({q.split for q in questions}):
        group = [q for q in questions if q.split == split]
        n_empty = sum(counts[q.id] == 0 for q in group)
        splits[split] = {
            "n_questions": len(group),
            "n_docs": sum(counts[q.id] for q in group),
            "n_empty": n_empty,
            "empty_corpus_pct": 100 * n_empty / len(group),
        }
    n_empty = sum(counts[q.id] == 0 for q in questions)
    stats = {
        "status": status,
        "n_questions": len(questions),
        "n_completed": len(completed),
        "completed_ids": sorted(completed),
        "n_docs": len(docs),
        "docs_per_question": {q.id: counts[q.id] for q in questions},
        "mean_docs_per_question": len(docs) / len(questions) if questions else 0,
        "n_empty": n_empty,
        "empty_corpus_pct": 100 * n_empty / len(questions) if questions else None,
        "credits_used": getattr(provider, "credits_used", 0),
        "audited_docs": auditor.checked if auditor else 0,
        "audit_dropped": auditor.dropped if auditor else 0,
        "audited_examples": auditor.examples if auditor else [],
        "splits": splits,
        "errors": errors,
    }
    staging = path.with_suffix(path.suffix + ".tmp")
    write_jsonl(staging, docs)
    staging.replace(path)
    stats_path = path.with_suffix(".stats.json")
    staging = stats_path.with_suffix(".json.tmp")
    staging.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    staging.replace(stats_path)


def _eligible(doc, question, seen, fetched):
    return (
        doc.question_id == question.id
        and doc.published_date is not None
        and doc.published_date < question.forecast_date
        and bool(doc.text.strip())
        and doc.url.startswith(("https://", "http://"))
        and not _is_market_page(doc.url)
        and doc.url not in seen
        and not has_later_date(f"{doc.title}\n{doc.text[:MAX_DOC_CHARS]}", question.forecast_date, fetched)
    )


def main(
    questions_path: str,
    out_path: str,
    provider: str,
    max_docs: int = 30,
    queries_per_q: int = 4,
    *,
    max_errors: int = 0,
    resume: bool = False,
    checkpoint_every: int = 1,
) -> None:
    """Write audited JSONL and .stats.json; preserve partial output on budget exhaustion or failure.

    A document whose text names a date after its question's forecast date, up to today, is dropped before the
    audit. A question whose queries, fetch or audit fail keeps no documents. The build raises once more than
    max_errors questions have failed. resume continues an earlier output, retrying its failed questions.
    """
    if provider not in PROVIDERS:
        raise ValueError("provider must be firecrawl, gdelt or tavily")
    if max_docs < 1 or queries_per_q < 1 or max_errors < 0 or checkpoint_every < 1:
        raise ValueError("max_docs, queries_per_q and checkpoint_every must be positive and max_errors non-negative")
    path = Path(out_path)
    stats_path = path.with_suffix(".stats.json")
    if not resume and (path.exists() or stats_path.exists()):
        raise FileExistsError("Output exists; choose a new out_path to preserve spending evidence")
    questions = read_jsonl(questions_path, Question)
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("Question ids must be unique")
    path.parent.mkdir(parents=True, exist_ok=True)
    docs = []
    completed = set()
    errors = []
    if resume and path.exists() and stats_path.exists():
        known = {q.id for q in questions}
        completed = set(json.loads(stats_path.read_text())["completed_ids"]) & known
        docs = [doc for doc in read_jsonl(path, Doc) if doc.question_id in completed]
    fetched = datetime.now(UTC).date()
    status = "complete"
    collector = None
    auditor = None
    current_id = None
    try:
        client = QueryClient.from_env() if questions else None
        auditor = Auditor(client=client)
        collector = PROVIDERS[provider].from_env()
        for question in questions:
            if question.id in completed:
                continue
            current_id = question.id
            exhausted = False
            try:
                queries = client.generate_queries(question, queries_per_q)
                candidates, seen = [], set()
                try:
                    for doc in collector.fetch(question, queries, max_docs=max_docs):
                        if _eligible(doc, question, seen, fetched):
                            candidates.append(replace(doc, text=doc.text[:MAX_DOC_CHARS]))
                            seen.add(doc.url)
                        if len(candidates) >= max_docs:
                            break
                except CreditBudgetExceeded:
                    exhausted = True
                # The audit runs on partial results too; budget exhaustion cannot bypass it.
                kept = auditor.filter(question, candidates)
            except (RuntimeError, requests.RequestException) as exc:
                if len(errors) >= max_errors:
                    raise
                # The question keeps no documents: an unaudited page never reaches the corpus.
                errors.append({"question_id": question.id, "error_type": type(exc).__name__})
                logger.warning("Skipping %s: %s", question.id, exc)
                continue
            docs.extend(kept)
            if exhausted:
                status = "budget_exhausted"
                break
            completed.add(question.id)
            if getattr(collector, "budget_exhausted", False) and len(completed) < len(questions):
                status = "budget_exhausted"
                break
            if len(completed) % checkpoint_every == 0:
                _write_checkpoint(path, questions, docs, completed, collector, auditor, status, errors)
    except Exception as exc:
        status = "error"
        errors.append({"question_id": current_id, "error_type": type(exc).__name__})
        raise
    finally:
        _write_checkpoint(path, questions, docs, completed, collector, auditor, status, errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    parser.add_argument("--max-docs", type=int, default=30)
    parser.add_argument("--queries-per-q", type=int, default=4)
    parser.add_argument("--max-errors", type=int, default=0, help="Questions that may fail before the build stops")
    parser.add_argument("--resume", action="store_true", help="Continue an existing output")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main(
        args.questions,
        args.out,
        args.provider,
        args.max_docs,
        args.queries_per_q,
        max_errors=args.max_errors,
        resume=args.resume,
        checkpoint_every=args.checkpoint_every,
    )
