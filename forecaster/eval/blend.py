"""The final forecast: the agent's seed-averaged probability blended with the market price at the forecast date.

Scores an eval run directory (``trajectories_seed<n>.jsonl``) and writes ``blend.json`` beside its ``summary.json``.
The blend weight is either given or fitted on a different run, never on the run it scores.
"""

import argparse
import json
import logging
import statistics
from collections import defaultdict
from pathlib import Path

from forecaster.metrics import INVALID_STRICT_P, brier
from forecaster.schema import Question, Trajectory, read_jsonl

logger = logging.getLogger(__name__)

DEFAULT_WEIGHT = 0.5
WEIGHT_GRID = tuple(i / 20 for i in range(21))


def seed_mean(trajs: list[Trajectory]) -> dict[str, float | None]:
    """Each question's mean probability over the seeds that answered; ``None`` where no seed did."""
    answers: dict[str, list[float]] = defaultdict(list)
    for t in trajs:
        answers[t.question_id].extend([] if t.probability is None else [t.probability])
    return {qid: statistics.fmean(ps) if ps else None for qid, ps in answers.items()}


def blend_forecast(model: float | None, market: float | None, weight: float) -> float:
    """``weight`` on the model and the rest on the market; the one present when the other is missing."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be in [0, 1], got {weight}.")
    if model is None and market is None:
        return INVALID_STRICT_P
    if model is None:
        return market
    if market is None:
        return model
    return weight * model + (1 - weight) * market


def score_blend(
    model: dict[str, float | None], market: dict[str, float], outcomes: dict[str, int], weight: float
) -> dict:
    """Mean Brier of the blend, the seed-averaged model and the market over the questions in ``outcomes``.

    A question no seed answered scores as p=0.5 for the model; ``market_brier`` covers questions with a price.
    """
    if not outcomes:
        raise ValueError("No resolved questions to score.")
    blended, alone, priced = [], [], []
    for qid, y in outcomes.items():
        p, m = model.get(qid), market.get(qid)
        blended.append(brier(blend_forecast(p, m, weight), y))
        alone.append(brier(INVALID_STRICT_P if p is None else p, y))
        priced.extend([] if m is None else [brier(m, y)])
    return {
        "n": len(outcomes),
        "weight": weight,
        "blend_brier": statistics.fmean(blended),
        "model_brier": statistics.fmean(alone),
        "market_brier": statistics.fmean(priced) if priced else None,
    }


def resolve_weight(model: dict[str, float | None], market: dict[str, float], outcomes: dict[str, int]) -> float:
    """The grid weight with the lowest blend Brier; ties go to the smaller weight on the model."""
    return min(WEIGHT_GRID, key=lambda w: (score_blend(model, market, outcomes, w)["blend_brier"], w))


def load_run(run_dir: str, questions: str) -> tuple[dict[str, float | None], dict[str, float], dict[str, int]]:
    """Seed-averaged probabilities, market prices and outcomes of the resolved questions of one eval run."""
    paths = sorted(Path(run_dir).glob("trajectories_seed*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No trajectories_seed*.jsonl under {run_dir}.")
    model = seed_mean([t for p in paths for t in read_jsonl(p, Trajectory)])
    qs = [q for q in read_jsonl(questions, Question) if q.outcome is not None and q.id in model]
    market = {q.id: q.market_prob for q in qs if q.market_prob is not None}
    return model, market, {q.id: q.outcome for q in qs}


def main(
    run_dir: str,
    questions: str,
    weight: float | None = None,
    fit_run_dir: str | None = None,
    fit_questions: str | None = None,
) -> dict:
    """Score ``run_dir`` with ``weight``, or with the weight fitted on ``fit_run_dir``; writes ``blend.json``."""
    if (fit_run_dir is None) != (fit_questions is None):
        raise ValueError("Pass --fit-run-dir and --fit-questions together.")
    if weight is not None and fit_run_dir is not None:
        raise ValueError("Pass --weight or a run to fit it on, not both.")
    if fit_run_dir is not None:
        if Path(fit_run_dir).resolve() == Path(run_dir).resolve():
            raise ValueError("The weight is fitted on a different run from the one it scores.")
        weight = resolve_weight(*load_run(fit_run_dir, fit_questions))
    elif weight is None:
        weight = DEFAULT_WEIGHT
    result = score_blend(*load_run(run_dir, questions), weight)
    result["weight_fitted_on"] = fit_run_dir
    (Path(run_dir) / "blend.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def cli(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True, help="Eval run directory holding trajectories_seed<n>.jsonl.")
    parser.add_argument("--questions", required=True, help="Questions JSONL the run was scored on.")
    parser.add_argument("--weight", type=float, default=None, help=f"Weight on the model (default {DEFAULT_WEIGHT}).")
    parser.add_argument("--fit-run-dir", default=None, help="Fit the weight on this other run, e.g. validation.")
    parser.add_argument("--fit-questions", default=None, help="Questions JSONL of --fit-run-dir.")
    return main(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger.info("Blend: %s", json.dumps(cli()))
