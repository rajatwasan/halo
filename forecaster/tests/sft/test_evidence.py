import json

from forecaster.schema import Trajectory, write_jsonl
from forecaster.sft import evidence
from forecaster.sft.evidence import judge_trajectory, parse_verdict, sample_pass_rate
from forecaster.tests.scripted_client import ScriptedClient, turn


def _traj(qid, answer="Futures imply 20%, so unlikely.\n<probability>0.2</probability>"):
    return Trajectory(
        question_id=qid,
        model="teacher",
        seed=0,
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"Question {qid}"},
            {"role": "assistant", "content": "", "reasoning_content": "SECRET-REASONING", "tool_calls": []},
            {"role": "tool", "tool_call_id": "c0", "name": "read", "content": "DOC-TEXT " + "x" * 5000},
            {"role": "assistant", "content": answer},
        ],
        probability=0.2,
        outcome=0,
        brier=0.04,
        n_tool_calls=1,
        finish="answer",
    )


def test_parse_verdict():
    assert parse_verdict('{"verdict": "pass", "reason": "cites the futures doc"}') is True
    assert parse_verdict('Sure.\n```json\n{"verdict": "FAIL"}\n```') is False
    assert parse_verdict("I think it passes") is None
    assert parse_verdict(None) is None
    # A judge that echoes the schema before answering is read by its last verdict.
    assert parse_verdict('Format: {"verdict": "pass"}. Answer: {"verdict": "fail"}') is False


def test_judge_sees_evidence_and_answer_not_reasoning_or_outcome():
    client = ScriptedClient([turn('{"verdict": "pass"}')])
    assert judge_trajectory(client, "judge", _traj("q1"), doc_chars=100) is True
    (request,) = client.requests
    prompt = request["messages"][-1]["content"]
    assert "Question q1" in prompt and "DOC-TEXT" in prompt and "Futures imply 20%" in prompt
    assert "x" * 101 not in prompt, "each tool result is cut to doc_chars"
    assert "SECRET-REASONING" not in prompt
    assert request["temperature"] == 0


def test_judge_failure_is_unjudged_not_a_crash():
    def boom(request):
        raise RuntimeError("HTTP 402")

    assert judge_trajectory(ScriptedClient(boom), "judge", _traj("q1")) is None


def test_sample_pass_rate_samples_with_a_fixed_seed(tmp_path):
    trajs = [_traj(f"q{i}") for i in range(50)]
    verdicts = {f"q{i}": ("pass" if i % 4 else "fail") for i in range(50)}
    verdicts["q1"] = "unsure"

    def reply(request):
        qid = request["messages"][-1]["content"].split("Question ")[1].split()[0]
        return turn(json.dumps({"verdict": verdicts[qid]}))

    report = sample_pass_rate(ScriptedClient(reply), "judge", trajs, sample=20, concurrency=4)
    again = sample_pass_rate(ScriptedClient(reply), "judge", trajs, sample=20, concurrency=4)
    assert report["sampled"] == 20 and report["question_ids"] == again["question_ids"]
    judged = [q for q in report["question_ids"] if verdicts[q] != "unsure"]
    passed = [q for q in judged if verdicts[q] == "pass"]
    assert report["judged"] == len(judged) and report["passed"] == len(passed)
    assert report["pass_rate"] == len(passed) / len(judged)
    assert sorted(report["failed_ids"]) == sorted(q for q in judged if verdicts[q] == "fail")

    write_jsonl(tmp_path / "t.jsonl", trajs)
    assert sample_pass_rate(ScriptedClient(reply), "judge", trajs, sample=500)["sampled"] == 50
    report = evidence.main(
        trajectories=str(tmp_path / "t.jsonl"),
        out=str(tmp_path / "r.json"),
        model="judge",
        sample=5,
        client=ScriptedClient(reply),
    )
    assert json.loads((tmp_path / "r.json").read_text()) == report
