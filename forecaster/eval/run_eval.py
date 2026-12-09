"""The one eval command: run the agent on a question split over its cached corpora, for several seeds, and score it.

Writes ``<out>/<model_slug>/trajectories_seed<n>.jsonl`` and ``summary.json`` (per-seed ``metrics.summarize``, their
mean and std, and per-source and per-category breakdowns).
"""

import argparse
import json
import logging
import os
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from forecaster.agent.endpoint import ChatEndpoint
from forecaster.agent.loop import run_episode
from forecaster.metrics import summarize
from forecaster.retrieval import CorpusIndex
from forecaster.schema import Doc, Question, Trajectory, read_jsonl, write_jsonl

logger = logging.getLogger(__name__)

DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_CONCURRENCY = 32


def resolve_model_slug(model: str, search: bool) -> str:
    """The results directory name: path separators flattened, the no-search ablation suffixed."""
    slug = model.strip("/").replace("/", "__")
    return slug if search else f"{slug}-no-search"


def build_indexes(questions: list[Question], docs: list[Doc]) -> dict[str, CorpusIndex]:
    """One index per question over its own docs, cut off at its forecast date."""
    by_question: dict[str, list[Doc]] = defaultdict(list)
    for d in docs:
        by_question[d.question_id].append(d)
    return {q.id: CorpusIndex(by_question[q.id], cutoff=q.forecast_date) for q in questions}


def _aggregate(per_seed: list[dict]) -> dict:
    mean, std = {}, {}
    for k in per_seed[0]:
        values = [s[k] for s in per_seed if s[k] is not None]
        mean[k] = statistics.fmean(values) if values else None
        std[k] = statistics.pstdev(values) if values else None
    return {"per_seed": per_seed, "mean": mean, "std": std}


def _summarize_groups(
    by_seed: dict[int, list[Trajectory]], group_of: dict[str, str], market: dict[str, float]
) -> dict[str, dict]:
    groups = sorted(set(group_of.values()))
    return {
        g: _aggregate(
            [summarize([t for t in trajs if group_of[t.question_id] == g], market) for trajs in by_seed.values()]
        )
        for g in groups
    }


def main(
    model: str,
    base_url: str,
    questions: str,
    corpus: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    out: str = "results/",
    search: bool = True,
    concurrency: int = DEFAULT_CONCURRENCY,
    temperature: float = 0.7,
    api_key_env: str | None = None,
    client=None,
    max_tokens: int | None = 4096,
    final_nudge: bool = True,
    thinking: bool = True,
    max_tool_calls_per_turn: int | None = None,
) -> dict:
    """Run and score every question for every seed; returns the summary it writes to ``summary.json``.

    ``client`` defaults to a ``ChatEndpoint`` on ``base_url`` keyed by the env var ``api_key_env``.
    """
    if not seeds:
        raise ValueError("Pass at least one seed.")
    qs = read_jsonl(questions, Question)
    indexes = build_indexes(qs, read_jsonl(corpus, Doc))
    if client is None:
        client = ChatEndpoint(base_url, api_key=os.environ[api_key_env] if api_key_env else None)
    run_dir = Path(out) / resolve_model_slug(model, search)
    run_dir.mkdir(parents=True, exist_ok=True)

    by_seed: dict[int, list[Trajectory]] = {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for seed in seeds:
            by_seed[seed] = list(
                pool.map(
                    lambda q, seed=seed: run_episode(
                        client,
                        model,
                        q,
                        indexes[q.id],
                        seed,
                        temperature=temperature,
                        search=search,
                        max_tokens=max_tokens,
                        final_nudge=final_nudge,
                        thinking=thinking,
                        max_tool_calls_per_turn=max_tool_calls_per_turn,
                    ),
                    qs,
                )
            )
            write_jsonl(run_dir / f"trajectories_seed{seed}.jsonl", by_seed[seed])
            logger.info("Seed %d done: %s", seed, Counter(t.finish for t in by_seed[seed]))

    market = {q.id: q.market_prob for q in qs if q.market_prob is not None}
    summary = {
        "config": {
            "model": model,
            "base_url": base_url,
            "questions": questions,
            "corpus": corpus,
            "seeds": list(seeds),
            "search": search,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "final_nudge": final_nudge,
            "thinking": thinking,
            "max_tool_calls_per_turn": max_tool_calls_per_turn,
        },
        "n_questions": len(qs),
        "n_empty_corpus": sum(1 for q in qs if len(indexes[q.id]) == 0),
        "finish_counts": dict(Counter(t.finish for trajs in by_seed.values() for t in trajs)),
        "overall": _aggregate([summarize(trajs, market) for trajs in by_seed.values()]),
        "by_source": _summarize_groups(by_seed, {q.id: q.source for q in qs}, market),
        "by_category": _summarize_groups(by_seed, {q.id: q.category for q in qs}, market),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def cli(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="Model name the endpoint serves.")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible base url, e.g. http://localhost:8000/v1")
    parser.add_argument("--questions", required=True, help="Questions JSONL.")
    parser.add_argument("--corpus", required=True, help="Corpus JSONL (docs of every question).")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--out", default="results/")
    parser.add_argument("--no-search", dest="search", action="store_false", help="Ablation: no tools, question only.")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=4096, help="Per-turn generation cap (thinking included).")
    parser.add_argument(
        "--no-final-nudge",
        dest="final_nudge",
        action="store_false",
        help="Play the last turn as the RL environment does: no final-answer prompt, tools still offered.",
    )
    parser.add_argument(
        "--no-thinking",
        dest="thinking",
        action="store_false",
        help="Ask the chat template for no thought channel, as the RL recipe's rollout_thinking: false does.",
    )
    parser.add_argument(
        "--max-tool-calls-per-turn",
        type=int,
        default=None,
        help="Keep only a turn's first calls, as the RL recipe's max_tool_calls_per_turn does; default: all.",
    )
    parser.add_argument("--api-key-env", default=None, help="Env var holding the endpoint's API key, if it needs one.")
    args = parser.parse_args(argv)
    return main(**vars(args))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = cli()
    logger.info("Overall mean: %s", json.dumps(summary["overall"]["mean"]))
    logger.info("Finish counts: %s", summary["finish_counts"])
