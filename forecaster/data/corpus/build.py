"""Build audited per-question corpora and checkpoint coverage and spending."""

import argparse
import json
from collections import Counter
from pathlib import Path

from forecaster.data.corpus.audit import Auditor, QueryClient
from forecaster.data.corpus.firecrawl import CreditBudgetExceeded, FirecrawlProvider
from forecaster.data.corpus.gdelt import GdeltProvider
from forecaster.schema import Question, read_jsonl, write_jsonl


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


def _eligible(doc, question, seen):
    return (
        doc.question_id == question.id
        and doc.published_date is not None
        and doc.published_date < question.forecast_date
        and bool(doc.text.strip())
        and doc.url.startswith(("https://", "http://"))
        and doc.url not in seen
    )


def main(questions_path: str, out_path: str, provider: str, max_docs: int = 30, queries_per_q: int = 4) -> None:
    """Write audited JSONL and .stats.json; preserve partial output on budget exhaustion or failure."""
    if provider not in {"firecrawl", "gdelt"}:
        raise ValueError("provider must be firecrawl or gdelt")
    if max_docs < 1 or queries_per_q < 1:
        raise ValueError("max_docs and queries_per_q must be positive")
    path = Path(out_path)
    if path.exists() or path.with_suffix(".stats.json").exists():
        raise FileExistsError("Output exists; choose a new out_path to preserve spending evidence")
    questions = read_jsonl(questions_path, Question)
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("Question ids must be unique")
    path.parent.mkdir(parents=True, exist_ok=True)
    docs = []
    completed = set()
    errors = []
    status = "complete"
    collector = None
    auditor = None
    current_id = None
    try:
        client = QueryClient.from_env() if questions else None
        auditor = Auditor(client=client)
        collector = FirecrawlProvider.from_env() if provider == "firecrawl" else GdeltProvider()
        for question in questions:
            current_id = question.id
            queries = client.generate_queries(question, queries_per_q)
            candidates, seen = [], set()
            exhausted = False
            try:
                for doc in collector.fetch(question, queries, max_docs=max_docs):
                    if _eligible(doc, question, seen):
                        candidates.append(doc)
                        seen.add(doc.url)
                    if len(candidates) >= max_docs:
                        break
            except CreditBudgetExceeded:
                exhausted = True
            # The audit runs on partial results too; budget exhaustion cannot bypass it.
            docs.extend(auditor.filter(question, candidates))
            if exhausted:
                status = "budget_exhausted"
                break
            completed.add(question.id)
            if getattr(collector, "budget_exhausted", False) and len(completed) < len(questions):
                status = "budget_exhausted"
                break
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
    parser.add_argument("--provider", choices=["firecrawl", "gdelt"], required=True)
    parser.add_argument("--max-docs", type=int, default=30)
    parser.add_argument("--queries-per-q", type=int, default=4)
    args = parser.parse_args()
    main(args.questions, args.out, args.provider, args.max_docs, args.queries_per_q)
