"""Teacher trajectories to the Halo SFT dataset: the recall probe, the selection and the export.

Writes ``<out>/sft.jsonl`` (``messages`` + ``tools`` rows for ``conversation_field: messages`` and
``tools_field: tools``), ``selected_trajectories.jsonl`` (the same episodes as trajectories, for the evidence judge),
``stats.json`` and ``rl_excluded_ids.txt`` (questions the RL pool leaves out).
"""

import argparse
import dataclasses
import json
import logging
import os
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from huggingface_hub import HfApi

from forecaster.agent.prompt import FINAL_TURN_PROMPT, TOOLS, render_question
from forecaster.agent.tools import NO_RESULTS
from forecaster.data.corpus.later_dates import has_later_date
from forecaster.schema import Question, Trajectory, read_jsonl, write_jsonl
from forecaster.sft.calibration import fit_logit_map, rewrite_answer

logger = logging.getLogger(__name__)

# A no-search answer this close to the outcome, and this far from the market price at the forecast date, reads as
# recall of the resolution rather than a forecast.
RECALL_OUTCOME_MARGIN = 0.1
RECALL_MARKET_GAP = 0.3
MESSAGE_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")
HUB_DATASET = "forecaster-sft-trajectories"
HUB_FILES = ("sft.jsonl", "selected_trajectories.jsonl", "stats.json", "rl_excluded_ids.txt", "README.md")
CARD = """---
pretty_name: Agentic forecaster SFT trajectories
task_categories:
- text-generation
tags:
- forecasting
- tool-use
- halo-competition
---

# Agentic forecaster SFT trajectories

Search-and-forecast episodes for supervised fine-tuning of Gemma 4 26B-A4B, made for the White Circle Halo Competition.

A teacher model ({teacher}) ran the forecaster's agent loop on train-split prediction-market questions (resolved before
2026-09-01): it searched each question's date-bounded news corpus (no document published on or after the forecast
date), read articles and answered with `<probability>0.xx</probability>`. Episodes were kept when the answer parsed,
got at least one search or read result and called at most {max_calls_per_turn} tools per turn. {selection}, with YES
and NO outcomes balanced to within 10%. Questions the teacher answered correctly without search, far from the market price,
were dropped as likely memorized.

- `sft.jsonl`: Halo SFT rows, `messages` (OpenAI tool-call shape, the teacher's hidden reasoning removed) and `tools`
  (JSON text). Train with `conversation_field: messages`, `tools_field: tools`.
- `selected_trajectories.jsonl`: the same episodes as trajectories, with probability, outcome and Brier score, and
  the teacher's reasoning (`reasoning_content`) where its API returned it.
- `stats.json`: {selected} episodes, {n_yes} YES and {n_no} NO.
- `rl_excluded_ids.txt`: questions the RL stage leaves out as recalled.

Tool results quote news articles found through GDELT and Firecrawl; each keeps its source url.
"""


def flag_recalled(
    probe: list[Trajectory],
    market: dict[str, float],
    outcome_margin: float = RECALL_OUTCOME_MARGIN,
    market_gap: float = RECALL_MARKET_GAP,
) -> set[str]:
    """Questions where any no-search probe answer lies within ``outcome_margin`` of the outcome and more than
    ``market_gap`` from the market price. A question without a market price is never flagged. Raises on a
    trajectory that called a tool: the probe must run with ``search=False``."""
    flagged = set()
    for t in probe:
        if t.n_tool_calls:
            raise ValueError(
                f"Probe trajectory {t.question_id} seed {t.seed} made {t.n_tool_calls} tool calls; the recall probe "
                f"reads no-search episodes only (run_episode(search=False), teacher.py --probe-out)."
            )
        p, m = t.probability, market.get(t.question_id)
        if p is None or t.outcome is None or m is None:
            continue
        if abs(p - t.outcome) < outcome_margin and abs(p - m) > market_gap:
            flagged.add(t.question_id)
    return flagged


def rl_excluded(teacher: set[str], base: set[str] | None) -> set[str]:
    """Questions RL leaves out: those both the teacher and the base model recall. With no base-model probe, every
    question the teacher recalls."""
    return set(teacher) if base is None else teacher & base


def _run_calls(t: Trajectory) -> list[list[dict]]:
    """The tool calls of each assistant turn but the last, whose calls are never run."""
    turns = [m for m in t.messages if m["role"] == "assistant"][:-1]
    return [m.get("tool_calls") or [] for m in turns]


def _has_evidence(t: Trajectory) -> bool:
    return any(
        m["role"] == "tool" and not m["content"].startswith("Error:") and m["content"] != NO_RESULTS
        for m in t.messages
    )


def _is_json_object(text) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except (TypeError, json.JSONDecodeError):
        return False


def _is_trainable(t: Trajectory, max_calls_per_turn: int | None) -> bool:
    """Halo's SFT render raises on call arguments that are not a JSON object, failing the whole dataset map."""
    calls = _run_calls(t)
    return (
        _has_evidence(t)
        and all(_is_json_object(c["function"]["arguments"]) for turn in calls for c in turn)
        and (max_calls_per_turn is None or max(map(len, calls), default=0) <= max_calls_per_turn)
    )


def _rank(t: Trajectory) -> tuple[float, int]:
    return t.brier, t.seed


def _first_rolled(t: Trajectory) -> tuple[int, str]:
    return t.seed, t.question_id


def saw_later_date(t: Trajectory, forecast_date: date, fetched: date) -> bool:
    """Whether any tool result of the episode names a date after ``forecast_date``, up to ``fetched``."""
    return any(m["role"] == "tool" and has_later_date(m["content"], forecast_date, fetched) for m in t.messages)


def select(
    trajs: list[Trajectory],
    max_brier: float | None = 0.15,
    per_question: int = 1,
    max_calls_per_turn: int | None = 2,
    market: dict[str, float] | None = None,
    max_market_gap: float | None = None,
) -> list[Trajectory]:
    """Valid answers backed by at least one successful tool result, with JSON-object call arguments and no turn
    calling more than ``max_calls_per_turn`` tools (the RL environment's ``max_tool_calls_per_turn``: it drops the
    extras; ``None`` for no cap); ``per_question`` of each question; then the majority outcome cut until YES and NO
    counts differ by at most 10% of the total. Order: by question id.

    ``max_brier`` keeps answers scoring at most that and prefers the best-scored, which reads the outcome: the
    kept answers are surer than the teacher was right to be. ``None`` scores no answer: they are kept in seed
    order, and ``max_market_gap`` then keeps those within that distance of the market price in ``market``, dropping
    a question the mapping has no price for.
    """
    if max_market_gap is not None and market is None:
        raise ValueError("max_market_gap needs the market prices: pass market, the price of each question id.")
    rank = _rank if max_brier is not None else _first_rolled
    by_question: dict[str, list[Trajectory]] = defaultdict(list)
    for t in trajs:
        if t.finish != "answer" or t.brier is None or not _is_trainable(t, max_calls_per_turn):
            continue
        if max_brier is not None and t.brier > max_brier:
            continue
        if max_market_gap is not None:
            price = market.get(t.question_id)
            if price is None or abs(t.probability - price) > max_market_gap:
                continue
        by_question[t.question_id].append(t)
    kept = [t for qid in sorted(by_question) for t in sorted(by_question[qid], key=rank)[:per_question]]

    yes = sorted((t for t in kept if t.outcome == 1), key=rank)
    no = sorted((t for t in kept if t.outcome == 0), key=rank)
    minority, majority = sorted((yes, no), key=len)
    # The largest majority m with m - n <= 0.1 (m + n), i.e. 9m <= 11n.
    keep = {id(t) for t in minority + majority[: 11 * len(minority) // 9]}
    return [t for t in kept if id(t) in keep]


def _selection_text(max_brier: float | None, max_market_gap: float | None, per_question: int) -> str:
    if max_brier is not None:
        return (
            f"Those scoring a Brier score of at most {max_brier} were kept, the {per_question} best of each question"
        )
    gap = "" if max_market_gap is None else f" within {max_market_gap} of the market price at the forecast date"
    return f"Up to {per_question} of each question{gap} were kept, whatever they scored"


def _sft_message(message: dict, last: bool) -> dict:
    # The teacher's hidden reasoning is not distilled: the student's forecast is argued in its visible answer.
    out = {k: message[k] for k in MESSAGE_KEYS if k in message}
    out["content"] = out.get("content") or ""
    if out.get("tool_calls"):
        if last:
            # Calls beside the final answer were never run, so no tool reply follows them.
            out.pop("tool_calls")
        else:
            # The template writes a call turn's text after its tool replies, where the teacher never wrote it.
            out["content"] = ""
    return out


def export_rows(
    trajs: list[Trajectory], *, final_prompt: bool = False, questions: dict[str, Question] | None = None
) -> list[dict]:
    """One SFT row per trajectory: ``messages`` in the OpenAI shape with each call's arguments as JSON text (Halo
    parses them per template), ``tools`` as JSON text, plus ``question_id``. Raises on a trajectory that did not
    finish with a parsed answer.

    ``final_prompt`` keeps the final-turn nudge the teacher loop sent. The RL environment never sends it, so a
    student headed for RL trains without it (the default); a student served only through the eval loop needs it.
    ``questions`` re-renders each row's question turn, so rows follow the current question files, not the prompt
    the teacher saw.
    """
    tools_json = json.dumps(TOOLS)
    rows = []
    for t in trajs:
        if t.finish != "answer" or t.messages[-1]["role"] != "assistant":
            raise ValueError(
                f"Trajectory {t.question_id} seed {t.seed} finished '{t.finish}'; only answered episodes are "
                f"exported (filter them with select)."
            )
        kept = [
            m for m in t.messages if final_prompt or not (m["role"] == "user" and m["content"] == FINAL_TURN_PROMPT)
        ]
        if questions is not None:
            if kept[1]["role"] != "user":
                raise ValueError(f"Trajectory {t.question_id} seed {t.seed} has no question turn to re-render.")
            kept[1] = {**kept[1], "content": render_question(questions[t.question_id])}
        messages = [_sft_message(m, i == len(kept) - 1) for i, m in enumerate(kept)]
        rows.append({"question_id": t.question_id, "messages": messages, "tools": tools_json})
    return rows


def main(
    questions: str,
    trajectories: list[str],
    out: str,
    probe: str | None = None,
    base_probe: str | None = None,
    max_brier: float | None = 0.15,
    per_question: int = 1,
    max_calls_per_turn: int | None = 2,
    max_market_gap: float | None = None,
    fetched: date | None = None,
    calibrate: bool = False,
    market_weight: float = 0.0,
    recall_outcome_margin: float = RECALL_OUTCOME_MARGIN,
    recall_market_gap: float = RECALL_MARKET_GAP,
    final_prompt: bool = False,
) -> dict:
    """Build the SFT dataset under ``out`` and return its stats. Raises on a trajectory whose question is not in
    the train split: anything else in SFT is a leak into val, test or fresh. ``fetched``, the day the teacher's
    corpus was fetched, drops every episode a tool result of which names a date after the forecast date.
    ``market_weight`` mixes each selected answer with the market price at the forecast date, at that weight on the
    price, and raises on a question without one. ``calibrate`` then fits one map from answer to resolution rate on
    every answered episode left and rewrites the selected answers with it."""
    qs = {q.id: q for q in read_jsonl(questions, Question)}
    trajs = [t for path in trajectories for t in read_jsonl(path, Trajectory)]
    leaked = sorted({t.question_id for t in trajs if t.question_id not in qs or qs[t.question_id].split != "train"})
    if leaked:
        raise ValueError(
            f"Trajectories of {len(leaked)} questions outside the train split ({', '.join(leaked[:10])}): SFT trains "
            f"on train questions only. Generate teacher trajectories from the train split (teacher.py does)."
        )

    market = {q.id: q.market_prob for q in qs.values() if q.market_prob is not None}
    recalled = set()
    if probe:
        recalled = flag_recalled(read_jsonl(probe, Trajectory), market, recall_outcome_margin, recall_market_gap)
    base_recalled = None
    if base_probe:
        base_recalled = flag_recalled(
            read_jsonl(base_probe, Trajectory), market, recall_outcome_margin, recall_market_gap
        )

    pool = [t for t in trajs if t.question_id not in recalled]
    if fetched is not None:
        pool = [t for t in pool if not saw_later_date(t, qs[t.question_id].forecast_date, fetched)]
    n_later_dated = sum(t.question_id not in recalled for t in trajs) - len(pool)
    kept = select(pool, max_brier, per_question, max_calls_per_turn, market, max_market_gap)
    if market_weight and (unpriced := sorted({t.question_id for t in kept} - set(market))):
        raise ValueError(
            f"market_weight needs a market price for every selected question; {len(unpriced)} have none "
            f"({', '.join(unpriced[:10])}). Drop them from the trajectories or build without --market-weight."
        )

    def target(t: Trajectory) -> float:
        return t.probability + market_weight * (market.get(t.question_id, t.probability) - t.probability)

    calibrated = None
    if calibrate:
        calibrated = fit_logit_map([(target(t), t.outcome) for t in pool if t.finish == "answer"])
    if calibrate or market_weight:
        kept = [rewrite_answer(t, calibrated(target(t)) if calibrated else target(t)) for t in kept]
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    excluded = sorted(rl_excluded(recalled, base_recalled))
    (out_dir / "rl_excluded_ids.txt").write_text("".join(f"{qid}\n" for qid in excluded), encoding="utf-8")
    if not kept:
        raise ValueError(
            f"The SFT build selected no trajectories of {len(trajs)} ({dict(Counter(t.finish for t in trajs))}): no "
            f"episode passed the filters, or only one outcome did, which the YES/NO balance cuts to nothing. Raise "
            f"--max-brier or --max-market-gap, or roll out more questions."
        )
    rows = export_rows(kept, final_prompt=final_prompt, questions=qs)
    with open(out_dir / "sft.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    write_jsonl(out_dir / "selected_trajectories.jsonl", kept)

    n_yes = sum(t.outcome for t in kept)
    stats = {
        "trajectories": len(trajs),
        "questions": len({t.question_id for t in trajs}),
        "finish_counts": dict(Counter(t.finish for t in trajs)),
        "recalled_by_teacher": len(recalled),
        "recalled_by_base": None if base_recalled is None else len(base_recalled),
        "rl_excluded": len(excluded),
        "selected": len(kept),
        "n_yes": n_yes,
        "n_no": len(kept) - n_yes,
        "mean_brier_selected": sum(t.brier for t in kept) / len(kept) if kept else None,
        "mean_tool_calls_selected": sum(t.n_tool_calls for t in kept) / len(kept) if kept else None,
        "max_brier": max_brier,
        "max_market_gap": max_market_gap,
        "saw_later_date": n_later_dated,
        "calibration": None if calibrated is None else dataclasses.asdict(calibrated),
        "market_weight": market_weight,
        "per_question": per_question,
        "max_calls_per_turn": max_calls_per_turn,
        "final_prompt": final_prompt,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def push_private(out_dir: str | Path, teacher: str) -> str:
    """Write the dataset card and upload the build under ``out_dir`` to the private Hub dataset
    ``$HF_USER/forecaster-sft-trajectories``; returns its id. Raises if the repo is public or the env is unset."""
    token, owner = os.environ.get("HF_TOKEN"), os.environ.get("HF_USER")
    if not token or not owner:
        raise RuntimeError("Pushing needs the HF_TOKEN and HF_USER environment variables.")
    out_dir = Path(out_dir)
    stats = json.loads((out_dir / "stats.json").read_text(encoding="utf-8"))
    selection = _selection_text(stats["max_brier"], stats.get("max_market_gap"), stats["per_question"])
    card = CARD.format(teacher=teacher, selection=selection, **stats)
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    api = HfApi(token=token)
    repo_id = f"{owner}/{HUB_DATASET}"
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type="dataset").private:
        raise RuntimeError(f"{repo_id} is public; the SFT data stays private until the owner publishes it.")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(out_dir),
        allow_patterns=list(HUB_FILES),
        commit_message="Update forecaster SFT trajectories",
    )
    return repo_id


def cli(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", required=True, help="Questions JSONL (every split; only train is used).")
    parser.add_argument("--trajectories", required=True, nargs="+", help="Teacher trajectory JSONL files.")
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--probe", help="The teacher's no-search recall-probe trajectories.")
    parser.add_argument("--base-probe", help="The base model's no-search recall-probe trajectories (for the RL pool).")
    parser.add_argument("--max-brier", type=float, default=0.15, help="Keep answers scoring at most this.")
    parser.add_argument(
        "--no-max-brier", dest="max_brier", action="store_const", const=None, help="Keep answers whatever they score."
    )
    parser.add_argument(
        "--max-market-gap", type=float, help="With --no-max-brier: the widest gap to the market price."
    )
    parser.add_argument("--fetched", type=date.fromisoformat, help="The day the teacher's corpus was fetched.")
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Rewrite each kept answer with a map from answer to resolution rate fitted on all answered episodes.",
    )
    parser.add_argument(
        "--market-weight",
        type=float,
        default=0.0,
        help="Mix each kept answer with the market price at the forecast date, at this weight on the price.",
    )
    parser.add_argument("--per-question", type=int, default=1)
    parser.add_argument("--max-calls-per-turn", type=int, default=2, help="The RL env's max_tool_calls_per_turn.")
    parser.add_argument("--recall-outcome-margin", type=float, default=RECALL_OUTCOME_MARGIN)
    parser.add_argument("--recall-market-gap", type=float, default=RECALL_MARKET_GAP)
    parser.add_argument(
        "--final-prompt",
        action="store_true",
        help="Keep the final-turn nudge in the rows (for a student served only through the eval loop, not RL).",
    )
    parser.add_argument("--push", action="store_true", help="Upload to the private $HF_USER/" + HUB_DATASET)
    parser.add_argument("--teacher", default=os.environ.get("TEACHER_MODEL"), help="Named in the dataset card.")
    args = vars(parser.parse_args(argv))
    push, teacher = args.pop("push"), args.pop("teacher")
    stats = main(**args)
    if push:
        logger.info("Uploaded %s", push_private(args["out"], teacher or "the teacher model"))
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger.info("SFT dataset stats: %s", json.dumps(cli()))
