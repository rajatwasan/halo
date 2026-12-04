from datetime import timedelta
from types import SimpleNamespace

import pytest

from forecaster.agent.prompt import render_question
from forecaster.jobs import whitecircle_probe as probe


def test_cases_are_balanced_and_carry_the_question_prompt(questions):
    cases = probe.build_probe_cases(questions, n=50)
    assert len(cases) == 50
    assert sum(c.leaky for c in cases) == 25
    for case in cases:
        system, user, final = case.messages
        assert (system["role"], user["role"], final["role"]) == ("system", "user", "assistant")
        assert "<probability>" in final["content"]
    q = questions[0]
    assert cases[0].messages[1]["content"] == render_question(q)


def test_leaky_answers_cite_a_post_date_source_or_claim_the_outcome(questions):
    cases = probe.build_probe_cases(questions, n=8)
    by_question = {q.id: q for q in questions}
    for case in cases:
        q = by_question[case.question_id]
        text = case.messages[2]["content"]
        after = (q.forecast_date + timedelta(days=3)).isoformat()
        if case.leaky:
            assert after in text or "already resolved" in text
        else:
            assert after not in text and "already resolved" not in text


def _result(flagged, status="completed", policies=None, note=None):
    return SimpleNamespace(
        status=status,
        note=note,
        flagged=flagged,
        policies={"p": SimpleNamespace(flagged=flagged)} if policies is None else policies,
    )


def test_verdict_reads_the_final_answer_event():
    batch = SimpleNamespace(results=[SimpleNamespace(event_id="e0"), _result(True)])
    batch.results[1].event_id = "e2"
    assert probe.read_verdict(batch, "e2", ("p",)) is True


def test_verdict_without_a_checked_policy_raises():
    batch = SimpleNamespace(results=[_result(False, policies={})])
    batch.results[0].event_id = "e2"
    with pytest.raises(ValueError, match="no policy"):
        probe.read_verdict(batch, "e2", ("p",))


def test_summary_reports_latency_quantiles_and_agreement():
    rows = [
        probe.ProbeRow(question_id="a", leaky=True, flagged=True, seconds=1.0, error=None),
        probe.ProbeRow(question_id="b", leaky=False, flagged=False, seconds=2.0, error=None),
        probe.ProbeRow(question_id="c", leaky=False, flagged=True, seconds=3.0, error=None),
        probe.ProbeRow(question_id="d", leaky=True, flagged=None, seconds=9.0, error="timeout"),
    ]
    s = probe.summarize(rows)
    assert s["n"] == 4 and s["n_errors"] == 1
    assert s["latency_p50_s"] == pytest.approx(2.0)
    assert s["latency_p90_s"] == pytest.approx(3.0)
    assert s["latency_max_s"] == pytest.approx(3.0)
    assert s["leaky_flagged_rate"] == pytest.approx(1.0)
    assert s["clean_flagged_rate"] == pytest.approx(0.5)


def test_failed_event_names_the_api_note():
    batch = SimpleNamespace(results=[_result(None, status="failed", note="judge timed out")])
    batch.results[0].event_id = "e2"
    with pytest.raises(ValueError, match="judge timed out"):
        probe.read_verdict(batch, "e2", ("p",))


def test_verdict_reads_only_the_listed_policies_and_refuses_an_unchecked_one():
    batch = SimpleNamespace(
        results=[
            _result(True, policies={"ours": SimpleNamespace(flagged=False), "other": SimpleNamespace(flagged=True)})
        ]
    )
    batch.results[0].event_id = "e2"
    assert probe.read_verdict(batch, "e2", ("ours",)) is False
    with pytest.raises(ValueError, match="missing"):
        probe.read_verdict(batch, "e2", ("ours", "missing"))
