"""Assemble dated, deduplicated market splits and a reproducible audit report."""

import argparse
import json
import logging
import math
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import UTC, date, datetime
from pathlib import Path

from forecaster.data.questions import kalshi, manifold, metaculus, polymarket
from forecaster.data.questions.dedupe import assign_groups
from forecaster.schema import Question, write_jsonl

try:
    from huggingface_hub import HfApi
except ImportError:
    HfApi = None

logger = logging.getLogger(__name__)
SPLITS = ("train", "val", "test", "fresh")
SOURCES = ("polymarket", "kalshi", "metaculus", "manifold")
CATEGORY_TOKENS = (
    (
        "politics",
        frozenset(
            {"politics", "elections", "election", "government", "geopolitics", "president", "congress", "war", "world"}
        ),
    ),
    ("economy", frozenset({"economy", "economics", "economic", "inflation", "gdp", "fed", "rates", "unemployment"})),
    (
        "finance",
        frozenset({"finance", "financial", "crypto", "cryptocurrency", "bitcoin", "stocks", "markets", "business"}),
    ),
    (
        "sports",
        frozenset(
            {"sports", "sport", "football", "soccer", "basketball", "baseball", "tennis", "hockey", "nfl", "nba"}
        ),
    ),
    ("technology", frozenset({"technology", "tech", "ai", "artificial", "intelligence", "computing", "software"})),
    ("science", frozenset({"science", "climate", "weather", "health", "medicine", "space", "biology", "physics"})),
    ("entertainment", frozenset({"entertainment", "culture", "movies", "music", "awards", "oscars", "television"})),
)


def normalize_category(category: str) -> str:
    """Map platform subcategories to broad domains before enforcing the cap."""
    tokens = set(re.findall(r"[a-z0-9]+", category.lower()))
    return next((name for name, aliases in CATEGORY_TOKENS if tokens & aliases), "other")


def split_for_date(resolved: date) -> str | None:
    if resolved < date(2026, 9, 1):
        return "train"
    if resolved < date(2026, 10, 1):
        return "val"
    if resolved <= date(2026, 12, 1):
        return "test"
    if date(2026, 12, 3) <= resolved <= date(2026, 12, 17):
        return "fresh"
    return None


def resolves_past_horizon(q: Question, horizon: date | None) -> bool:
    """Whether ``q`` resolved early from a schedule that ends after ``horizon``."""
    return (
        horizon is not None
        and q.outcome is not None
        and q.scheduled_close_date is not None
        and q.scheduled_close_date > horizon
    )


def cap_categories(questions: list[Question], limit: int | None = None, seed: int = 1234) -> list[Question]:
    """Keep the largest feasible subset with every category at most one quarter."""
    buckets = defaultdict(list)
    for question in sorted(questions, key=lambda q: q.id):
        buckets[question.category].append(question)
    size = min(len(questions), limit) if limit is not None else len(questions)
    while size:
        feasible = sum(min(len(bucket), size // 4) for bucket in buckets.values())
        if feasible >= size:
            break
        size = feasible
    rng = random.Random(seed)
    selected = []
    counts = Counter()
    for category in sorted(buckets):
        rng.shuffle(buckets[category])
    while len(selected) < size:
        for category in sorted(buckets):
            if buckets[category] and counts[category] < size // 4:
                selected.append(buckets[category].pop())
                counts[category] += 1
                if len(selected) == size:
                    break
    return sorted(selected, key=lambda q: q.id)


def prepare_questions(
    questions: list[Question],
    *,
    min_volume: float = 100,
    min_forecasters: int = 20,
    category_cap: bool = True,
    limits: dict[str, int] | None = None,
    as_of: date | None = None,
    horizon: date | None = None,
) -> list[Question]:
    """Filter prices/activity, keep one event representative, then cap each split.

    ``horizon`` is the last resolution day the fetch could see. A resolved market scheduled to end after it is
    dropped: it is known only because it resolved early (mostly YES), while its peers that will run to their
    scheduled end (mostly NO) are still open and missing.
    """
    as_of = as_of or datetime.now(UTC).date()
    eligible = []
    for q in questions:
        split = split_for_date(q.resolve_date)
        threshold = min_forecasters if q.source == "metaculus" else min_volume
        if q.forecast_date > as_of or split is None or (split == "fresh") != (q.outcome is None):
            continue
        if resolves_past_horizon(q, horizon):
            continue
        if q.outcome not in (None, 0, 1) or not q.open_date < q.forecast_date < q.close_date <= q.resolve_date:
            continue
        if q.market_prob is None or not math.isfinite(q.market_prob) or not 0.05 <= q.market_prob <= 0.95:
            continue
        if q.volume is None or not math.isfinite(q.volume) or q.volume < threshold:
            continue
        eligible.append(replace(q, split=split, category=normalize_category(q.category)))
    # Keep the earliest resolution so later duplicates cannot enter held-out splits.
    representatives = {}
    for q in sorted(assign_groups(eligible), key=lambda q: (q.resolve_date, q.id)):
        representatives.setdefault(q.dedupe_group, q)
    selected = list(representatives.values())
    if category_cap:
        selected = [
            q
            for split in SPLITS
            for q in cap_categories([item for item in selected if item.split == split], (limits or {}).get(split))
        ]
    return sorted(selected, key=lambda q: (q.split, q.id))


def push_private(out_dir: Path) -> None:
    """Upload only split files and their report to a private Hub dataset."""
    token = os.environ.get("HF_TOKEN")
    owner = os.environ.get("HF_USER")
    if HfApi is None:
        raise RuntimeError("Install forecaster/requirements-data.txt to use --push")
    if not token or not owner:
        raise RuntimeError("--push requires HF_TOKEN and HF_USER environment variables")
    api = HfApi(token=token)
    repo_id = f"{owner}/forecaster-questions"
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type="dataset").private:
        raise RuntimeError("Refusing to upload questions to a public Hugging Face repository")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(out_dir),
        allow_patterns=[f"{split}.jsonl" for split in SPLITS] + ["report.json"],
        commit_message="Update date-bounded forecaster questions",
    )


def main(
    out_dir: str,
    since: date,
    until: date,
    *,
    push: bool = False,
    min_volume: float = 100,
    min_forecasters: int = 20,
    limits: dict[str, int] | None = None,
    as_of: date | None = None,
    sources: tuple[str, ...] = SOURCES,
) -> None:
    """Write all four splits plus audit evidence; raise if any requested source was unavailable."""
    if since > until:
        raise ValueError("since must be on or before until")
    as_of = as_of or datetime.now(UTC).date()
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    fetched, failures = [], []
    source_counts = {}
    for adapter in (polymarket, kalshi, metaculus, manifold):
        name = adapter.__name__.rsplit(".", 1)[-1]
        if name not in sources:
            continue
        source_counts[name] = {}
        for mode in ("resolved", "open"):
            try:
                # Metaculus has no traded volume; its forecaster floor applies after the fetch.
                floor = {} if adapter is metaculus else {"min_volume": min_volume}
                rows = (
                    adapter.fetch_resolved(since, until, **floor)
                    if mode == "resolved"
                    else adapter.fetch_open(until, **floor)
                )
                rows = [q for q in rows if since <= q.resolve_date <= until]
                fetched.extend(rows)
                source_counts[name][mode] = len(rows)
            except Exception as error:
                # Preserve successful sources, but never report a partial fetch as complete.
                failure = {"source": name, "mode": mode, "error_type": type(error).__name__}
                failures.append(failure)
                logger.error("Source unavailable: %s %s (%s)", name, mode, type(error).__name__)
    questions = prepare_questions(
        fetched, min_volume=min_volume, min_forecasters=min_forecasters, limits=limits, as_of=as_of, horizon=until
    )
    report = {
        "since": since.isoformat(),
        "until": until.isoformat(),
        "seed": 1234,
        "as_of": as_of.isoformat(),
        "captured_at": datetime.now(UTC).isoformat(),
        "min_volume": min_volume,
        "min_forecasters": min_forecasters,
        "limits": limits,
        "requested_sources": list(sources),
        "sources": source_counts,
        "failures": failures,
        "fetched": len(fetched),
        "dropped_past_horizon": sum(resolves_past_horizon(q, until) for q in fetched),
        "retained": len(questions),
        "splits": {},
        "samples": {},
    }
    for split in SPLITS:
        rows = [q for q in questions if q.split == split]
        write_jsonl(output / f"{split}.jsonl", rows)
        report["splits"][split] = {
            "n": len(rows),
            "sources": dict(Counter(q.source for q in rows)),
            "categories": dict(Counter(q.category for q in rows)),
        }
        report["samples"][split] = [asdict(q) for q in random.Random(1234).sample(rows, min(10, len(rows)))]
    report["targets"] = {"train": 3000, "val": 300, "test": 500, "fresh": 100}
    report["targets_met"] = all(
        report["splits"][split]["n"] >= minimum for split, minimum in report["targets"].items()
    )
    report["status"] = "incomplete" if failures else "complete"
    (output / "report.json").write_text(json.dumps(report, default=str, indent=2) + "\n", encoding="utf-8")
    logger.info("Counts per split: %s", {split: report["splits"][split]["n"] for split in SPLITS})
    if failures:
        raise RuntimeError("Question build incomplete; see report.json for unavailable sources")
    if push:
        push_private(output)


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--since", type=date.fromisoformat, required=True)
    parser.add_argument("--until", type=date.fromisoformat, required=True)
    parser.add_argument("--as-of", type=date.fromisoformat, help="Reject sampled forecast dates after this UTC day")
    parser.add_argument("--push", action="store_true", help="Upload to an existing or new private HF dataset")
    parser.add_argument("--cache", help="Cache public API responses for reproducible reruns")
    parser.add_argument("--min-volume", type=float, default=100)
    parser.add_argument("--min-forecasters", type=int, default=20)
    parser.add_argument("--max-train", type=int, default=5000)
    parser.add_argument("--max-val", type=int, default=300)
    parser.add_argument("--max-test", type=int, default=500)
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    args = parser.parse_args()
    if args.cache:
        os.environ["FORECASTER_HTTP_CACHE"] = args.cache
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main(
        args.out,
        args.since,
        args.until,
        push=args.push,
        as_of=args.as_of,
        min_volume=args.min_volume,
        min_forecasters=args.min_forecasters,
        limits={"train": args.max_train, "val": args.max_val, "test": args.max_test},
        sources=tuple(args.sources),
    )


if __name__ == "__main__":
    cli()
