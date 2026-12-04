import re

import pytest

from forecaster.schema import Trajectory, read_jsonl, write_jsonl
from forecaster.sft import teacher
from forecaster.tests.scripted_client import ScriptedClient, tool_call, turn


def _client(fail_seed=None):
    """Searches once, then answers; a request for ``fail_seed`` fails. The no-search probe answers at once."""

    def reply(request):
        if request["seed"] == fail_seed:
            raise RuntimeError("HTTP 503")
        if "tools" not in request:
            return turn("From memory.\n<probability>0.40</probability>")
        if request["messages"][-1]["role"] == "tool":
            return turn("Evidence says no.\n<probability>0.15</probability>")
        return turn(tool_calls=[tool_call("search", {"query": request["messages"][1]["content"][:20]})])

    return ScriptedClient(reply)


@pytest.fixture
def files(questions, docs, tmp_path):
    write_jsonl(tmp_path / "q.jsonl", questions)
    write_jsonl(tmp_path / "c.jsonl", docs)
    return tmp_path


def _run(files, client, **kwargs):
    return teacher.main(
        questions=str(files / "q.jsonl"),
        corpus=str(files / "c.jsonl"),
        out=str(files / "t.jsonl"),
        model="teacher-model",
        client=client,
        **kwargs,
    )


def test_teacher_rolls_out_train_questions_only(files, questions):
    client = _client()
    stats = _run(files, client, rollouts=3)
    trajs = read_jsonl(files / "t.jsonl", Trajectory)
    train_ids = {q.id for q in questions if q.split == "train"}
    assert {t.question_id for t in trajs} == train_ids
    assert sorted(t.seed for t in trajs) == [0, 1, 2] * len(train_ids)
    assert all(t.finish == "answer" and t.n_tool_calls == 1 and t.model == "teacher-model" for t in trajs)
    assert stats["written"] == 3 and stats["errors"] == 0
    # The episodes ran on the shared loop: tools offered, the question rendered with its forecast date.
    assert all("tools" in r for r in client.requests)
    assert all(re.search(r"Today's date: \d{4}-\d{2}-\d{2}", r["messages"][1]["content"]) for r in client.requests)


def test_teacher_resumes_and_retries_failed_episodes(files):
    stats = _run(files, _client(fail_seed=1), rollouts=3)
    assert stats["written"] == 2 and stats["errors"] == 1
    assert sorted(t.seed for t in read_jsonl(files / "t.jsonl", Trajectory)) == [0, 2]

    client = _client()
    stats = _run(files, client, rollouts=3)
    assert stats["written"] == 1 and stats["skipped"] == 2
    assert {r["seed"] for r in client.requests} == {1}
    assert sorted(t.seed for t in read_jsonl(files / "t.jsonl", Trajectory)) == [0, 1, 2]


def test_teacher_caps_questions(files, questions):
    many = [q.__class__(**{**q.__dict__, "id": f"{q.id}-{i}"}) for q in questions for i in range(5)]
    write_jsonl(files / "q.jsonl", many)
    _run(files, _client(), rollouts=1, max_questions=2)
    first = {t.question_id for t in read_jsonl(files / "t.jsonl", Trajectory)}
    assert len(first) == 2 and all(qid.startswith("pm-001-") for qid in first)
    # The cap draws the same questions every run, so a resumed run extends, never reshuffles.
    (files / "t.jsonl").unlink()
    _run(files, _client(), rollouts=1, max_questions=2)
    assert {t.question_id for t in read_jsonl(files / "t.jsonl", Trajectory)} == first


def test_teacher_recall_probe_runs_without_search(files):
    client = _client()
    stats = _run(files, client, rollouts=1, probe_out=str(files / "probe.jsonl"), probe_rollouts=2)
    probe = read_jsonl(files / "probe.jsonl", Trajectory)
    assert len(probe) == 2 and all(t.n_tool_calls == 0 and t.probability == 0.4 for t in probe)
    assert stats["probe_written"] == 2
    assert sum("tools" not in r for r in client.requests) == 2


def test_teacher_resume_survives_a_truncated_last_line_and_refuses_another_model(files):
    _run(files, _client(), rollouts=2)
    path = files / "t.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    path.write_text(lines[0] + lines[1][:40])  # killed mid-write
    stats = _run(files, _client(), rollouts=2)
    assert stats["written"] == 1 and stats["skipped"] == 1
    assert sorted(t.seed for t in read_jsonl(path, Trajectory)) == [0, 1]

    with pytest.raises(ValueError, match="teacher-model"):
        teacher.main(
            questions=str(files / "q.jsonl"),
            corpus=str(files / "c.jsonl"),
            out=str(path),
            model="other-model",
            client=_client(),
        )


def test_teacher_interrupt_cancels_queued_episodes(files, questions):
    many = [q.__class__(**{**q.__dict__, "id": f"{q.id}-{i}"}) for q in questions for i in range(20)]
    write_jsonl(files / "q.jsonl", many)

    def reply(request):
        raise KeyboardInterrupt

    client = ScriptedClient(reply)
    with pytest.raises(KeyboardInterrupt):
        _run(files, client, rollouts=3, concurrency=2)
    assert len(client.requests) < 10, "queued episodes must not run after an interrupt"
