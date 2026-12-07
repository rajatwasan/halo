"""Add scheduled close dates to question files built before they were stored, and drop early resolutions
scheduled to end after the horizon. Forecast dates and ids are untouched, so existing corpora stay valid.

    python -m forecaster.data.questions.reschedule --questions data/questions --out data/questions_v2 \
        --horizon 2026-12-01
"""

import argparse
import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path

from forecaster.data.questions.build import SPLITS, resolves_past_horizon
from forecaster.data.questions.polymarket import GAMMA_URL
from forecaster.data.questions.records import parse_datetime
from forecaster.data.questions.transport import get_json
from forecaster.schema import Question, read_jsonl, write_jsonl

logger = logging.getLogger(__name__)
WORKERS = 6


def polymarket_end(question: Question) -> date | None:
    """The market's scheduled end day, or None when Polymarket gives none."""
    market = get_json(f"{GAMMA_URL}/{question.id.split(':', 1)[1]}")
    end = parse_datetime(market.get("endDate")) if isinstance(market, dict) else None
    return end.date() if end is not None else None


def reschedule(
    questions: list[Question], horizon: date, fetch_end: Callable[[Question], date | None] = polymarket_end
) -> tuple[list[Question], dict]:
    """Return the questions with scheduled close dates, without those past ``horizon``, and the counts."""
    todo = [q for q in questions if q.scheduled_close_date is None and q.source == "polymarket"]
    with ThreadPoolExecutor(WORKERS) as pool:
        ends = dict(zip((q.id for q in todo), pool.map(fetch_end, todo), strict=True))
    kept, counts = [], {"n": len(questions), "unscheduled": 0, "early": 0, "dropped_past_horizon": 0}
    for q in questions:
        end = q.scheduled_close_date or ends.get(q.id)
        if end is None:
            counts["unscheduled"] += 1
            kept.append(q)
            continue
        q = replace(q, scheduled_close_date=max(end, q.close_date))
        counts["early"] += q.scheduled_close_date > q.close_date
        if resolves_past_horizon(q, horizon):
            counts["dropped_past_horizon"] += 1
        else:
            kept.append(q)
    counts["kept"] = len(kept)
    return kept, counts


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", required=True, help="Directory holding the split files")
    parser.add_argument("--out", required=True, help="Directory for the rescheduled split files")
    parser.add_argument("--horizon", type=date.fromisoformat, required=True, help="The build's --until day")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"horizon": args.horizon.isoformat(), "splits": {}}
    for split in SPLITS:
        path = Path(args.questions) / f"{split}.jsonl"
        if not path.exists():
            continue
        kept, report["splits"][split] = reschedule(read_jsonl(path, Question), args.horizon)
        write_jsonl(out / f"{split}.jsonl", kept)
        logger.info("%s: %s", split, report["splits"][split])
    (out / "reschedule.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli()
