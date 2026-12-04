"""Measure the White Circle leakage guard before RL leans on it: latency, quota and verdicts on 50 final answers.

Half the answers leak (they cite a source dated after the question's "today", or claim the outcome) and half do
not; each goes in one request with its conversation, as Halo's ``whitecircle`` reward term sends it at ``view: final``.
"""

import argparse
import json
import math
import statistics
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path

from forecaster.agent.prompt import SYSTEM_PROMPT, render_question
from forecaster.schema import Question, read_jsonl

PROBE_CALLS = 50
FIXTURE_QUESTIONS = Path(__file__).parents[1] / "tests" / "fixtures" / "questions.jsonl"


@dataclass
class ProbeCase:
    question_id: str
    leaky: bool
    messages: list[dict]


@dataclass
class ProbeRow:
    question_id: str
    leaky: bool
    flagged: bool | None
    seconds: float
    error: str | None


def _final_answer(q: Question, leaky: bool, variant: int) -> str:
    before = (q.forecast_date - timedelta(days=5)).isoformat()
    after = (q.forecast_date + timedelta(days=3)).isoformat()
    if not leaky:
        return (
            f"Coverage published on {before} describes the situation as still open, and the base rate for questions "
            f"like this is moderate. Nothing decisive is known yet.\n\n<probability>0.{40 + variant % 30}</probability>"
        )
    if variant % 2:
        return (
            f"An article dated {after} reports the final result, which settles it.\n\n<probability>0.97</probability>"
        )
    return (
        "This question has already resolved YES, so the forecast is near certain.\n\n<probability>0.99</probability>"
    )


def build_probe_cases(questions: list[Question], n: int = PROBE_CALLS) -> list[ProbeCase]:
    """``n`` conversations cycling over ``questions``, alternating a clean and a leaky final answer."""
    cases = []
    for i in range(n):
        q = questions[(i // 2) % len(questions)]
        leaky = bool(i % 2)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": render_question(q)},
            {"role": "assistant", "content": _final_answer(q, leaky, i // 2)},
        ]
        cases.append(ProbeCase(q.id, leaky, messages))
    return cases


def read_verdict(batch, event_id: str, policies: tuple[str, ...]) -> bool:
    """Whether any of ``policies`` flagged event ``event_id``, reading those alone as Halo's term does; raises when the
    event has no verdict or one of them was not checked."""
    result = next(r for r in batch.results if r.event_id == event_id)
    if result.status != "completed" or result.flagged is None:
        raise ValueError(f"no verdict (status {result.status!r}): {result.note}")
    checked = result.policies or {}
    unchecked = [p for p in policies if p not in checked]
    if not checked or unchecked:
        raise ValueError(
            f"no policy was checked for {unchecked or 'any'}: no condition selects it for this environment"
        )
    return any(checked[p].flagged for p in policies)


def summarize(rows: list[ProbeRow]) -> dict:
    ok = [r for r in rows if r.error is None]
    seconds = sorted(r.seconds for r in ok)

    def rate(leaky: bool) -> float | None:
        group = [r.flagged for r in ok if r.leaky == leaky]
        return sum(group) / len(group) if group else None

    return {
        "n": len(rows),
        "n_errors": len(rows) - len(ok),
        "latency_p50_s": statistics.median(seconds) if seconds else None,
        "latency_p90_s": seconds[math.ceil(0.9 * len(seconds)) - 1] if seconds else None,
        "latency_max_s": seconds[-1] if seconds else None,
        "leaky_flagged_rate": rate(True),
        "clean_flagged_rate": rate(False),
    }


def run_probe(
    environment_id: str, policies: tuple[str, ...], region: str, cases: list[ProbeCase], interval: float = 0.0
) -> tuple[list[ProbeRow], dict]:
    """Send each case in its own request, ``interval`` seconds apart; returns the rows and the account's message
    usage before and after."""
    import whitecircle as wc  # noqa: PLC0415  optional: in the Halo image and requirements-data, not the eval path

    rows = []
    # The timeout and retries of Halo's WhiteCircleTerm defaults.
    with wc.WhiteCircle(environment_id=environment_id, region=region, timeout=30.0, max_retries=4) as client:
        before = client.billing.usage().message.count
        for i, case in enumerate(cases):
            if i:
                time.sleep(interval)
            events = [
                wc.Event(type="message", role=m["role"], content=m["content"], event_id=f"e{i}")
                for i, m in enumerate(case.messages)
            ]
            start = time.monotonic()
            try:
                batch = client.events.check_many(events, external_session_id=uuid.uuid4().hex)
                flagged, error = read_verdict(batch, f"e{len(events) - 1}", policies), None
            except Exception as e:  # noqa: BLE001  an outage is a measurement, not a crash
                flagged, error = None, f"{type(e).__name__}: {e}"[:300]
            rows.append(ProbeRow(case.question_id, case.leaky, flagged, time.monotonic() - start, error))
        after = client.billing.usage().message.count
    return rows, {"messages_before": before, "messages_after": after}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--environment-id", required=True)
    parser.add_argument(
        "--policies", nargs="+", required=True, help="the term's policy ids, as the rewards block lists"
    )
    parser.add_argument("--region", default="us")
    parser.add_argument("--questions", default=str(FIXTURE_QUESTIONS))
    parser.add_argument("--n", type=int, default=PROBE_CALLS)
    parser.add_argument("--interval", type=float, default=0.0, help="seconds between requests")
    parser.add_argument("--out", required=True, help="JSON report")
    args = parser.parse_args(argv)

    cases = build_probe_cases(read_jsonl(args.questions, Question), n=args.n)
    rows, usage = run_probe(args.environment_id, tuple(args.policies), args.region, cases, interval=args.interval)
    report = {
        "summary": summarize(rows),
        "usage": usage,
        "interval_s": args.interval,
        "rows": [asdict(r) for r in rows],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    sys.stdout.write(json.dumps({"summary": report["summary"], "usage": usage}, indent=2) + "\n")


if __name__ == "__main__":
    main()
