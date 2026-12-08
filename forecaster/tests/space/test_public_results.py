import json

import pytest

from forecaster.schema import Trajectory, read_jsonl, write_jsonl
from forecaster.space import public_results


def _traj(read_text):
    messages = [
        {"role": "user", "content": "q" * 1000},
        {"role": "tool", "name": "search", "tool_call_id": "a", "content": "s" * 1000},
        {"role": "tool", "name": "read", "tool_call_id": "b", "content": read_text},
        {"role": "assistant", "content": "<probability>0.3</probability>"},
    ]
    return Trajectory("q1", "m", 0, messages, 0.3, 1, 0.49, 2, "answer")


def test_trim_read_results_cuts_only_long_read_results():
    long = public_results.trim_read_results(_traj("x" * 5000), limit=400)
    assert long.messages[2]["content"] == "x" * 400 + public_results.CUT_NOTE
    assert long.messages[0]["content"] == "q" * 1000 and long.messages[1]["content"] == "s" * 1000
    assert (long.probability, long.outcome, long.brier) == (0.3, 1, 0.49)
    short = _traj("x" * 400)
    assert public_results.trim_read_results(short, limit=400) == short


def test_export_run_tags_the_role_and_keeps_scores(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    summary = {"config": {"model": "eval-abc"}, "overall": {"mean": {"brier": 0.2}}}
    (run / "summary.json").write_text(json.dumps(summary))
    (run / "blend.json").write_text(json.dumps({"weight": 0.15}))
    write_jsonl(run / "trajectories_seed0.jsonl", [_traj("x" * 5000)])
    out = public_results.export_run(run, tmp_path / "out", "RL")
    exported = json.loads((out / "summary.json").read_text())
    assert exported["config"] == {"model": "eval-abc", "role": "RL", "read_excerpt_chars": 400}
    assert exported["overall"] == summary["overall"]
    assert json.loads((out / "blend.json").read_text()) == {"weight": 0.15}
    (traj,) = read_jsonl(out / "trajectories_seed0.jsonl", Trajectory)
    assert len(traj.messages[2]["content"]) == 400 + len(public_results.CUT_NOTE)
    with pytest.raises(FileExistsError):
        public_results.export_run(run, tmp_path / "out", "RL")


def test_export_run_refuses_an_unknown_role_or_an_empty_run(tmp_path):
    with pytest.raises(ValueError, match="role"):
        public_results.export_run(tmp_path, tmp_path / "out", "Winner")
    with pytest.raises(FileNotFoundError, match="trajectories_seed"):
        public_results.export_run(tmp_path, tmp_path / "out", "RL")
    assert not (tmp_path / "out").exists()
