"""The evidence check: an LLM judge reads a sample of teacher trajectories and says whether each final forecast is
justified by the documents the agent retrieved, rather than by knowledge of how the question resolved.

The judge is any OpenAI-compatible endpoint; by default OpenRouter (``OPENROUTER_API_KEY``) serving ``JUDGE_MODEL``.
"""

import argparse
import json
import logging
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from forecaster.agent.endpoint import ChatEndpoint
from forecaster.schema import Trajectory, read_jsonl

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_SAMPLE = 200
# Enough of each tool result to check a citation against while keeping a sample of 200 inside a small budget.
DOC_CHARS = 2_000
SAMPLE_SEED = 1234

JUDGE_PROMPT = """You audit a forecasting agent. It was given a yes/no question and a date, searched a news corpus \
published before that date, and gave a probability. Decide whether its final answer is justified by the evidence it \
retrieved below.

PASS: the final reasoning cites or summarizes facts that appear in the retrieved documents, and the probability \
follows plausibly from them (or from stated base rates).
FAIL: the reasoning relies on facts absent from the documents, claims to know how the question resolved, refers to \
events after the question's date, or the probability does not follow from the stated evidence.

{question}

--- Retrieved tool results (truncated) ---
{evidence}

--- Final answer ---
{answer}

Reply with JSON only: {{"verdict": "pass" or "fail", "reason": "<one sentence>"}}"""

_VERDICT = re.compile(r'"verdict"\s*:\s*"(pass|fail)"', re.IGNORECASE)


def parse_verdict(text: str | None) -> bool | None:
    """The reply's last verdict: ``True`` for a pass, ``False`` for a fail, ``None`` when it holds none."""
    found = _VERDICT.findall(text or "")
    return found[-1].lower() == "pass" if found else None


def build_judge_prompt(traj: Trajectory, doc_chars: int = DOC_CHARS) -> str:
    """The question turn, every tool result cut to ``doc_chars`` and the final answer; never the teacher's hidden
    reasoning or the outcome."""
    question = next(m["content"] for m in traj.messages if m["role"] == "user")
    results = [m for m in traj.messages if m["role"] == "tool"]
    evidence = "\n\n".join(f"[{m.get('name', 'tool')}] {m['content'][:doc_chars]}" for m in results) or "(none)"
    return JUDGE_PROMPT.format(question=question, evidence=evidence, answer=traj.messages[-1]["content"])


def judge_trajectory(client, model: str, traj: Trajectory, doc_chars: int = DOC_CHARS) -> bool | None:
    """The judge's verdict on ``traj``; ``None`` when the request fails or the reply holds no verdict."""
    messages = [{"role": "user", "content": build_judge_prompt(traj, doc_chars)}]
    try:
        response = client.chat.completions.create(model=model, messages=messages, temperature=0)
        return parse_verdict(response.choices[0].message.content)
    except Exception as e:
        logger.warning("Judging %s seed %d failed: %r", traj.question_id, traj.seed, e)
        return None


def sample_pass_rate(
    client, model: str, trajs: list[Trajectory], sample: int = DEFAULT_SAMPLE, concurrency: int = 8
) -> dict:
    """Judge a seeded sample of ``sample`` trajectories; the pass rate is over those that got a verdict."""
    picked = random.Random(SAMPLE_SEED).sample(trajs, min(sample, len(trajs)))
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        verdicts = list(pool.map(lambda t: judge_trajectory(client, model, t), picked))
    judged = [(t, v) for t, v in zip(picked, verdicts, strict=True) if v is not None]
    passed = sum(v for _, v in judged)
    return {
        "judge_model": model,
        "sampled": len(picked),
        "judged": len(judged),
        "passed": passed,
        "pass_rate": passed / len(judged) if judged else None,
        "question_ids": [t.question_id for t in picked],
        "failed_ids": [t.question_id for t, v in judged if not v],
    }


def main(
    trajectories: str,
    out: str,
    model: str,
    base_url: str = DEFAULT_BASE_URL,
    api_key_env: str = "OPENROUTER_API_KEY",
    sample: int = DEFAULT_SAMPLE,
    concurrency: int = 8,
    client=None,
) -> dict:
    """Judge a sample of the trajectories in ``trajectories`` and write the report to ``out``."""
    if client is None:
        client = ChatEndpoint(base_url, api_key=os.environ[api_key_env])
    report = sample_pass_rate(client, model, read_jsonl(trajectories, Trajectory), sample, concurrency)
    Path(out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def cli(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trajectories", required=True, help="Trajectory JSONL, e.g. the selected SFT set.")
    parser.add_argument("--out", required=True, help="Report JSON.")
    parser.add_argument("--model", default=os.environ.get("JUDGE_MODEL"), help="Default: $JUDGE_MODEL.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--sample", type=int, default=DEFAULT_SAMPLE)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args(argv)
    if not args.model:
        parser.error("--model is required when JUDGE_MODEL is unset")
    return main(**vars(args))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = cli()
    logger.info("Evidence pass rate: %s (%d judged)", report["pass_rate"], report["judged"])
