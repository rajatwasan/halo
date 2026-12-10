"""Calendar dates a text names after a forecast date, and the pass that drops such documents from a corpus file.

A page fetched after the forecast date can carry text added later whatever publication date it reports. A date
after the day the page was fetched is a plan, not a report, and is kept.
"""

import argparse
import calendar
import json
import logging
import re
from datetime import date
from pathlib import Path

from forecaster.schema import Doc, Question, read_jsonl, write_jsonl

logger = logging.getLogger(__name__)
_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name[:3]: i for name, i in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_MONTH_FIRST = re.compile(rf"\b({_MONTH})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(20\d\d)\b", re.IGNORECASE)
_DAY_FIRST = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH})\.?,?\s+(20\d\d)\b", re.IGNORECASE)
_ISO = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")


def named_dates(text: str) -> list[date]:
    """Every full calendar date ``text`` writes out (``March 3, 2026``, ``3 Mar 2026``, ``2026-03-03``); a date
    without a year or a day is not one."""
    parts = [(m[3], _MONTHS[m[1].lower()], m[2]) for m in _MONTH_FIRST.finditer(text)]
    parts += [(m[3], _MONTHS[m[2].lower()], m[1]) for m in _DAY_FIRST.finditer(text)]
    parts += [(m[1], m[2], m[3]) for m in _ISO.finditer(text)]
    dates = []
    for year, month, day in parts:
        try:
            dates.append(date(int(year), int(month), int(day)))
        except ValueError:
            continue
    return dates


def has_later_date(text: str, forecast_date: date, fetched: date) -> bool:
    """Whether ``text`` names a date after ``forecast_date`` and no later than ``fetched``, the day the text was
    fetched: a date the forecaster could not have read about."""
    return any(forecast_date < named <= fetched for named in named_dates(text))


def drop_later_dated(questions: list[Question], docs: list[Doc], fetched: date) -> list[Doc]:
    """``docs`` without those whose title or text names a later date for their question. Raises on a document
    of a question ``questions`` does not hold."""
    forecast_dates = {q.id: q.forecast_date for q in questions}
    unknown = sorted({d.question_id for d in docs} - forecast_dates.keys())
    if unknown:
        raise ValueError(
            f"Documents of {len(unknown)} questions the questions file does not hold ({', '.join(unknown[:10])}): "
            f"pass the questions file the corpus was built from."
        )
    return [d for d in docs if not has_later_date(f"{d.title}\n{d.text}", forecast_dates[d.question_id], fetched)]


def main(questions_path: str, corpus_path: str, out_path: str, fetched: date) -> dict:
    """Write the kept documents to ``out_path`` and the counts beside it as ``.later-dates.json``."""
    questions = read_jsonl(questions_path, Question)
    docs = read_jsonl(corpus_path, Doc)
    kept = drop_later_dated(questions, docs, fetched)
    with_docs = {d.question_id for d in docs}
    stats = {
        "fetched": fetched.isoformat(),
        "n_docs": len(docs),
        "n_dropped": len(docs) - len(kept),
        "n_questions_with_docs": len(with_docs),
        "n_questions_left_empty": len(with_docs - {d.question_id for d in kept}),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, kept)
    out.with_suffix(".later-dates.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fetched", required=True, type=date.fromisoformat, help="The day the corpus was fetched.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("Later-date pass: %s", json.dumps(main(args.questions, args.corpus, args.out, args.fetched)))
