"""Freeze an eval run over today's open markets as live forecasts.

The batch path of ``forecaster.live.forecast``: the corpora are collected first, one eval job plays every market,
and each market's trajectories become a snapshot and a ledger line under ``<out>``.
"""

import argparse
import json
import logging
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from forecaster.live.forecast import create_snapshot_dir, save_forecast
from forecaster.schema import Doc, Question, Trajectory, read_jsonl

logger = logging.getLogger(__name__)


def main(
    run_dir: str, questions: str, corpus: str, markets: str, model: str, out: str, blend_weight: float | None = None
) -> list[dict]:
    """Append one forecast per question of ``questions`` from the trajectories under ``run_dir``; returns the records.

    ``markets`` is a JSON file holding ``forecast_time`` and the raw payload of every market by question id.
    Raises when a question has no trajectory or no market payload, before anything is written.
    """
    paths = sorted(Path(run_dir).glob("trajectories_seed*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No trajectories_seed*.jsonl under {run_dir}.")
    trajs: dict[str, list[Trajectory]] = defaultdict(list)
    for path in paths:
        for t in read_jsonl(path, Trajectory):
            trajs[t.question_id].append(t)
    docs: dict[str, list[Doc]] = defaultdict(list)
    for d in read_jsonl(corpus, Doc):
        docs[d.question_id].append(d)
    frozen = json.loads(Path(markets).read_text(encoding="utf-8"))
    now = datetime.fromisoformat(frozen["forecast_time"])
    qs = read_jsonl(questions, Question)
    missing = [q.id for q in qs if q.id not in trajs or q.id not in frozen["markets"]]
    if missing:
        raise ValueError(f"No trajectory or market payload for: {', '.join(missing)}")
    return [
        save_forecast(
            q, frozen["markets"][q.id], docs[q.id], trajs[q.id], model, out, create_snapshot_dir(q, out, now), now,
            blend_weight,
        )
        for q in qs
    ]  # fmt: skip


def cli(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True, help="Eval run directory holding trajectories_seed*.jsonl.")
    parser.add_argument("--questions", required=True, help="The open markets the run played, as questions JSONL.")
    parser.add_argument("--corpus", required=True, help="The corpus JSONL the run searched.")
    parser.add_argument("--markets", required=True, help="JSON with forecast_time and each market's raw payload.")
    parser.add_argument("--model", required=True, help="Name the ledger records the forecasts under.")
    parser.add_argument("--out", default="fresh/")
    parser.add_argument(
        "--blend-weight",
        type=float,
        default=None,
        help="Weight on the model when blending with the market price; omit to report the model alone.",
    )
    return main(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for record in cli():
        logger.info("%s: p=%s (market %s)", record["question_id"], record["probability"], record["market_prob"])
