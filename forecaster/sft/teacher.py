"""Teacher rollouts on the train split: the shared agent loop on each question's cached corpus, plus the no-search
recall probe, appended to JSONL as episodes finish so an interrupted run resumes where it stopped.

The teacher is any OpenAI-compatible endpoint; by default Nebius Token Factory (``NEBIUS_BASE_URL``,
``NEBIUS_API_KEY``) serving ``TEACHER_MODEL``.
"""

import argparse
import dataclasses
import json
import logging
import os
import random
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from forecaster.agent.endpoint import ChatEndpoint
from forecaster.agent.loop import run_episode
from forecaster.eval.run_eval import build_indexes
from forecaster.schema import Doc, Question, Trajectory, read_jsonl
from forecaster.sft.spend import SpendMeter

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
# Fixed, so a capped run draws one subset and a resumed run extends it.
SUBSET_SEED = 1234


def _done(path: Path, model: str) -> set[tuple[str, int]]:
    """The (question, seed) pairs already in ``path``. A line cut off by a killed run is dropped from the file, so
    the episode reruns and later appends start on a fresh line. Raises when ``path`` holds another model's episodes."""
    if not path.exists():
        return set()
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            logger.warning("Dropping the truncated last line of %s", path)
            path.write_text("".join(lines[:-1]), encoding="utf-8")
    others = {r["model"] for r in rows} - {model}
    if others:
        raise ValueError(
            f"{path} holds episodes of {sorted(others)}, not {model}: write each teacher to its own file."
        )
    return {(r["question_id"], r["seed"]) for r in rows}


def _run_jobs(
    path: Path,
    model: str,
    jobs: list[tuple[Question, int]],
    episode: Callable[[Question, int], Trajectory],
    concurrency: int,
) -> tuple[int, int, int]:
    """Run the ``(question, seed)`` jobs not yet in ``path`` and append each finished episode to it. An episode the
    endpoint failed is not written, so the next run retries it; on any exception or interrupt the queued episodes
    are cancelled, not run. Returns (written, skipped, errors)."""
    done = _done(path, model)
    todo = [(q, seed) for q, seed in jobs if (q.id, seed) not in done]
    written = errors = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        with open(path, "a", encoding="utf-8") as f:
            futures = [pool.submit(episode, q, seed) for q, seed in todo]
            for future in as_completed(futures):
                t = future.result()
                if t.finish == "error":
                    errors += 1
                    continue
                f.write(json.dumps(dataclasses.asdict(t), ensure_ascii=False) + "\n")
                f.flush()
                written += 1
                if written % 50 == 0:
                    logger.info("%s: %d/%d written, %d errors", path.name, written, len(todo), errors)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return written, len(jobs) - len(todo), errors


def resolve_train_questions(questions: list[Question], max_questions: int | None) -> list[Question]:
    """The train split, capped to ``max_questions`` drawn by a fixed seed, so a resumed run extends one subset."""
    train = sorted((q for q in questions if q.split == "train"), key=lambda q: q.id)
    random.Random(SUBSET_SEED).shuffle(train)
    return train[:max_questions] if max_questions is not None else train


def main(
    questions: str,
    corpus: str,
    out: str,
    model: str,
    base_url: str = DEFAULT_BASE_URL,
    api_key_env: str = "NEBIUS_API_KEY",
    rollouts: int = 3,
    max_questions: int | None = None,
    probe_out: str | None = None,
    probe_rollouts: int = 1,
    concurrency: int = 16,
    temperature: float = 0.7,
    client=None,
    max_spend: float | None = None,
    prompt_price: float = 0.0,
    completion_price: float = 0.0,
) -> dict:
    """Roll the teacher out ``rollouts`` times on each train question (seeds ``0..rollouts-1``) into ``out``, and
    with ``probe_out`` run the no-search probe ``probe_rollouts`` times. Returns the run's counts."""
    qs = resolve_train_questions(read_jsonl(questions, Question), max_questions)
    if client is None:
        client = ChatEndpoint(base_url, api_key=os.environ[api_key_env])
    if max_spend is not None:
        # Once the ceiling is reached every remaining episode fails unwritten, so a later run resumes them.
        client = SpendMeter(client, prompt_price, completion_price, max_spend)
    logger.info("Teacher %s on %d train questions, %d rollouts each", model, len(qs), rollouts)

    indexes = build_indexes(qs, read_jsonl(corpus, Doc))
    written, skipped, errors = _run_jobs(
        Path(out),
        model,
        [(q, seed) for q in qs for seed in range(rollouts)],
        lambda q, seed: run_episode(client, model, q, indexes[q.id], seed, temperature=temperature),
        concurrency,
    )
    stats = {
        "questions": len(qs),
        "empty_corpus": sum(1 for q in qs if len(indexes[q.id]) == 0),
        "written": written,
        "skipped": skipped,
        "errors": errors,
    }
    if max_spend is not None:
        stats["metered_spend"] = round(client.spent, 2)
        logger.info("Metered spend after rollouts: $%.2f of $%.2f", client.spent, max_spend)
    if probe_out:
        stats["probe_written"], stats["probe_skipped"], stats["probe_errors"] = _run_jobs(
            Path(probe_out),
            model,
            [(q, seed) for q in qs for seed in range(probe_rollouts)],
            lambda q, seed: run_episode(client, model, q, None, seed, temperature=temperature, search=False),
            concurrency,
        )
    if max_spend is not None:
        stats["metered_spend"] = round(client.spent, 2)
    return stats


def cli(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", required=True, help="Questions JSONL; only the train split is rolled out.")
    parser.add_argument("--corpus", required=True, help="Corpus JSONL for those questions.")
    parser.add_argument("--out", required=True, help="Trajectory JSONL, appended to and resumed.")
    parser.add_argument("--model", default=os.environ.get("TEACHER_MODEL"), help="Default: $TEACHER_MODEL.")
    parser.add_argument("--base-url", default=os.environ.get("NEBIUS_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--api-key-env", default="NEBIUS_API_KEY", help="Env var holding the endpoint's API key.")
    parser.add_argument("--rollouts", type=int, default=3)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--probe-out", help="Also run the no-search recall probe into this JSONL.")
    parser.add_argument("--probe-rollouts", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-spend", type=float, help="Stop sending requests once this many dollars are metered.")
    parser.add_argument("--prompt-price", type=float, default=0.0, help="Dollars per prompt token, for --max-spend.")
    parser.add_argument("--completion-price", type=float, default=0.0, help="Dollars per completion token.")
    args = parser.parse_args(argv)
    if not args.model:
        parser.error("--model is required when TEACHER_MODEL is unset")
    return main(**vars(args))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger.info("Teacher run: %s", json.dumps(cli()))
