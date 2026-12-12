import dataclasses
import json
from datetime import timedelta
from pathlib import Path

import datasets
import jinja2
import pytest
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

from forecaster.agent.prompt import FINAL_TURN_PROMPT, SYSTEM_PROMPT, TOOLS, render_question
from forecaster.schema import Trajectory, read_jsonl, write_jsonl
from forecaster.sft import build_sft
from forecaster.sft.build_sft import export_rows, flag_recalled, rl_excluded, select

REPO = Path(__file__).resolve().parents[3]
TEMPLATE = REPO / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"


def _traj(qid, outcome, p, *, seed=0, n_tool_calls=2, finish="answer"):
    """An episode whose ``n_tool_calls`` searches, made one per turn, each returned a result."""
    messages = [{"role": "system", "content": ""}, {"role": "user", "content": ""}]
    for i in range(n_tool_calls):
        call = {"id": f"c{i}", "type": "function", "function": {"name": "search", "arguments": '{"query": "x"}'}}
        messages += [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"c{i}", "name": "search", "content": "[1] A result"},
        ]
    messages.append({"role": "assistant", "content": f"<probability>{p}</probability>"})
    return Trajectory(
        question_id=qid,
        model="teacher",
        seed=seed,
        messages=messages,
        probability=p,
        outcome=outcome,
        brier=None if p is None else (p - outcome) ** 2,
        n_tool_calls=n_tool_calls,
        finish=finish,
    )


def _mirrored(trajs):
    """Each trajectory and its YES/NO mirror image (``<id>~``), so the outcome balancing leaves the set alone."""
    mirrors = [
        _traj(
            f"{t.question_id}~",
            1 - t.outcome,
            None if t.probability is None else 1 - t.probability,
            seed=t.seed,
            n_tool_calls=t.n_tool_calls,
            finish=t.finish,
        )
        for t in trajs
    ]
    return trajs + mirrors


def _ids(trajs):
    return sorted(t.question_id for t in trajs if not t.question_id.endswith("~"))


def _episode(q, p=0.2, reasoning="hidden chain of thought"):
    """A full teacher episode: search, read, answer after the final-turn nudge, as ``run_episode`` writes it."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_question(q)},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": reasoning,
            "tool_calls": [
                {"id": "c0", "type": "function", "function": {"name": "search", "arguments": '{"query": "fed cut"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c0", "name": "search", "content": "[1] Fed holds\nurl: https://e.com/a"},
        {
            "role": "assistant",
            "content": "Reading the top hit.",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"url": "https://e.com/a"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "Fed holds\n\nFutures imply 20%."},
        {"role": "user", "content": FINAL_TURN_PROMPT},
        {"role": "assistant", "content": f"Futures imply a low chance.\n<probability>{p}</probability>"},
    ]
    t = _traj(q.id, q.outcome, p)
    t.messages = messages
    return t


def test_select_drops_format_errors_and_high_brier():
    trajs = _mirrored(
        [
            _traj("a", 1, 0.9),
            _traj("b", 1, None, finish="format_error"),
            _traj("c", 1, None, finish="max_turns"),
            _traj("d", 0, 0.6),  # brier 0.36
            _traj("e", 0, 0.1, finish="error"),
            _traj("f", 0, 0.38),  # brier 0.1444, kept at the default 0.15
        ]
    )
    assert _ids(select(trajs)) == ["a", "f"]
    assert _ids(select(trajs, max_brier=0.05)) == ["a"]


def test_select_without_a_brier_cap_keeps_wrong_answers_and_prefers_none():
    wrong, right = _traj("q", 1, 0.2, seed=0), _traj("q", 1, 0.95, seed=1)
    trajs = [wrong, right, _traj("r", 0, 0.7, seed=0)]
    assert select(trajs) == [], "the default cap drops both first-seed answers and the balance the rest"
    kept = select(trajs, max_brier=None)
    assert [(t.question_id, t.seed, t.probability) for t in kept] == [("q", 0, 0.2), ("r", 0, 0.7)]


def test_select_by_market_gap_reads_the_price_not_the_outcome():
    trajs = [_traj("near", 1, 0.3), _traj("far", 1, 0.9), _traj("unpriced", 1, 0.5), _traj("no", 0, 0.5)]
    market = {"near": 0.4, "far": 0.4, "no": 0.45}
    kept = select(trajs, max_brier=None, market=market, max_market_gap=0.15)
    assert sorted(t.question_id for t in kept) == ["near", "no"]
    with pytest.raises(ValueError, match="market"):
        select(trajs, max_brier=None, max_market_gap=0.15)


def test_select_balances_yes_no_within_10pct():
    assert select([_traj("only-yes", 1, 0.95)]) == [], "one class alone cannot be balanced"
    yes = [_traj(f"y{i}", 1, 0.95 - i * 0.01) for i in range(30)]
    no = [_traj(f"n{i}", 0, 0.1) for i in range(10)]
    kept = select(yes + no)
    n_yes = sum(t.outcome for t in kept)
    n_no = len(kept) - n_yes
    assert n_no == 10, "the minority class is never cut"
    assert abs(n_yes - n_no) <= 0.1 * len(kept)
    assert n_yes == 12  # the largest majority within 10%: (12 - 10) / 22 <= 0.1, (13 - 10) / 23 > 0.1
    # The majority keeps its best-scored trajectories.
    assert {t.question_id for t in kept if t.outcome == 1} == {f"y{i}" for i in range(12)}


def test_select_one_per_question_best_brier():
    trajs = [_traj("q", 1, 0.8, seed=0), _traj("q", 1, 0.95, seed=1), _traj("q", 1, 0.85, seed=2)]
    trajs += [_traj("r", 0, 0.1, seed=s) for s in range(3)]
    kept = select(trajs)
    assert [(t.question_id, t.seed) for t in kept] == [("q", 1), ("r", 0)]
    assert len(select(trajs, per_question=2)) == 4


def test_select_drops_no_evidence():
    kept = select(_mirrored([_traj("a", 1, 0.95, n_tool_calls=0), _traj("b", 0, 0.05, n_tool_calls=1)]))
    assert _ids(kept) == ["b"]


def _with_turns(t, calls_per_turn):
    t.messages = [{"role": "system", "content": ""}, {"role": "user", "content": ""}]
    for n in calls_per_turn:
        calls = [
            {"id": f"c{i}", "type": "function", "function": {"name": "search", "arguments": "{}"}} for i in range(n)
        ]
        t.messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        t.messages += [{"role": "tool", "tool_call_id": f"c{i}", "name": "search", "content": "hit"} for i in range(n)]
    t.messages.append({"role": "assistant", "content": "<probability>0.9</probability>"})
    t.n_tool_calls = sum(calls_per_turn)
    return t


def test_select_drops_turns_over_the_rl_call_cap():
    # The RL environment runs at most max_tool_calls_per_turn calls and drops the rest; SFT must not teach more.
    within, over = _with_turns(_traj("a", 1, 0.9), [2, 1, 2]), _with_turns(_traj("b", 1, 0.9), [2, 3])
    trajs = [within, over, _traj("a~", 0, 0.1), _traj("b~", 0, 0.1)]
    assert _ids(select(trajs)) == ["a"]
    assert _ids(select(trajs, max_calls_per_turn=3)) == ["a", "b"]
    assert _ids(select(trajs, max_calls_per_turn=None)) == ["a", "b"]


def test_recall_probe_flags_known_questions():
    market = {"known": 0.3, "near_market": 0.8, "wrong": 0.3}
    probes = [
        _traj("known", 1, 0.95, n_tool_calls=0),  # right, confident, far above the market: memorized
        _traj("near_market", 1, 0.95, n_tool_calls=0),  # right but the market agreed: not evidence of recall
        _traj("wrong", 0, 0.95, n_tool_calls=0),  # confident and wrong
        _traj("vague", 1, 0.6, n_tool_calls=0),
        _traj("unparsed", 1, None, n_tool_calls=0, finish="format_error"),
        _traj("unpriced", 1, 0.99, n_tool_calls=0),  # no market price to measure the gap against
    ]
    assert flag_recalled(probes, market) == {"known"}
    # One confident, correct rollout among several is enough to flag.
    probes.append(_traj("vague", 1, 0.99, seed=1, n_tool_calls=0))
    assert flag_recalled(probes, {**market, "vague": 0.5}) == {"known", "vague"}


def test_recall_probe_refuses_search_trajectories():
    with pytest.raises(ValueError, match="no-search"):
        flag_recalled([_traj("a", 1, 0.95, n_tool_calls=1)], {"a": 0.1})


def test_rl_excludes_only_what_both_models_recall():
    assert rl_excluded(teacher={"a", "b"}, base={"b", "c"}) == {"b"}
    # Without a base-model probe every teacher-recalled question stays out of RL too.
    assert rl_excluded(teacher={"a", "b"}, base=None) == {"a", "b"}


def _render(row: dict) -> str:
    """Render a row as Halo's SFT text path does: JSON tools and wire-form arguments parsed, then the chat template."""

    def raise_exception(message):
        raise jinja2.TemplateError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.globals["raise_exception"] = raise_exception
    messages = []
    for m in row["messages"]:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {**tc, "function": {**tc["function"], "arguments": json.loads(tc["function"]["arguments"])}}
                for tc in m["tool_calls"]
            ]
        messages.append(m)
    return env.from_string(TEMPLATE.read_text()).render(
        messages=messages, tools=json.loads(row["tools"]), bos_token="<bos>", add_generation_prompt=False
    )


def test_export_matches_halo_sft_schema(questions, tmp_path):
    q = next(q for q in questions if q.id == "pm-001")
    rows = export_rows([_episode(q)], final_prompt=True)
    (row,) = rows

    # The columns the SFT config names: conversation_field messages, tools_field tools (JSON text, one Arrow type).
    assert json.loads(row["tools"]) == TOOLS
    assert row["question_id"] == "pm-001"
    roles = [m["role"] for m in row["messages"]]
    # With final_prompt the nudge stays, for a student served only through the eval loop.
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "user", "assistant"]
    assert row["messages"][6]["content"] == FINAL_TURN_PROMPT
    # The template writes a call turn's text after its tool replies, so it is not trained there.
    assert row["messages"][4]["content"] == ""
    assert all(set(m) <= {"role", "content", "tool_calls", "tool_call_id", "name"} for m in row["messages"])
    assert all(isinstance(m["content"], str) for m in row["messages"])
    # The teacher's hidden reasoning is not distilled: the student answers with thinking off, in visible text.
    assert "hidden chain of thought" not in json.dumps(row)
    call = row["messages"][2]["tool_calls"][0]
    assert isinstance(call["function"]["arguments"], str)  # wire form; Halo parses it per template
    assert json.loads(call["function"]["arguments"]) == {"query": "fed cut"}

    # Through an Arrow round trip (every message gains every key, null-filled) the template still renders the
    # tool declarations, both calls with their arguments and the answer, and nothing the struct union adds.
    path = tmp_path / "sft.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (arrow_row,) = datasets.load_dataset("json", data_files=str(path), split="train")
    text = _render(arrow_row)
    assert text.count("<|tool>declaration:") == 2
    assert '<|tool_call>call:search{query:<|"|>fed cut<|"|>}<tool_call|>' in text
    assert '<|tool_call>call:read{url:<|"|>https://e.com/a<|"|>}<tool_call|>' in text
    assert "<|tool_response>response:search{value:" in text
    assert text.rstrip().endswith("<|turn>model\nFutures imply a low chance.\n<probability>0.2</probability><turn|>")
    assert text.count("<turn|>") == 5  # system, question, the tool-calling model turn, the nudge, the answer
    assert "Reading the top hit." not in text
    assert "null" not in text and "None" not in text
    assert text == _render(row)


def test_export_drops_unrun_calls_of_the_final_turn(questions):
    q = next(q for q in questions if q.id == "pm-001")
    t = _episode(q)
    t.messages[-1]["tool_calls"] = [
        {"id": "c9", "type": "function", "function": {"name": "search", "arguments": '{"query": "more"}'}}
    ]
    (row,) = export_rows([t])
    assert "tool_calls" not in row["messages"][-1]
    assert row["messages"][-1]["content"].endswith("<probability>0.2</probability>")


def test_select_requires_a_successful_tool_result_and_json_arguments(questions):
    q = next(q for q in questions if q.id == "pm-001")
    good = _episode(q, p=0.1)
    errors_only = _episode(q, p=0.1)
    errors_only.question_id = "errs"
    for m in errors_only.messages:
        if m["role"] == "tool":
            m["content"] = "Error: no document at 'x'"
    python_args = _episode(q, p=0.1)
    python_args.question_id = "pyargs"
    python_args.messages[2]["tool_calls"][0]["function"]["arguments"] = "{'query': 'fed cut'}"
    trajs = _mirrored([good, errors_only, python_args])
    for t in trajs[3:]:
        t.messages = [dict(m) for m in good.messages]
    assert _ids(select(trajs)) == ["pm-001"]


def test_cap_ignores_unrun_calls_of_the_final_turn():
    t = _with_turns(_traj("a", 1, 0.9), [2, 1])
    t.messages[-1]["tool_calls"] = [
        {"id": f"x{i}", "function": {"name": "search", "arguments": "{}"}} for i in range(3)
    ]
    assert _ids(select([t, _with_turns(_traj("a~", 0, 0.1), [1])])) == ["a"]


def test_export_refuses_non_answer(questions):
    q = next(q for q in questions if q.id == "pm-001")
    bad = _episode(q)
    bad.finish = "format_error"
    with pytest.raises(ValueError, match="format_error"):
        export_rows([bad])


def test_main_builds_dataset_from_train_only(questions, tmp_path):
    train = next(q for q in questions if q.split == "train")  # outcome 0
    yes = dataclasses.replace(train, id="pm-001-yes", outcome=1)
    val = next(q for q in questions if q.split == "val")
    write_jsonl(tmp_path / "q.jsonl", [*questions, yes])
    write_jsonl(tmp_path / "t.jsonl", [_episode(train, p=0.1), _episode(train, p=0.3), _episode(yes, p=0.9)])
    write_jsonl(tmp_path / "probe.jsonl", [_traj(train.id, 0, 0.5, n_tool_calls=0)])

    stats = build_sft.main(
        questions=str(tmp_path / "q.jsonl"),
        trajectories=[str(tmp_path / "t.jsonl")],
        probe=str(tmp_path / "probe.jsonl"),
        out=str(tmp_path / "out"),
    )
    rows = [json.loads(line) for line in (tmp_path / "out/sft.jsonl").read_text().splitlines()]
    answers = {r["question_id"]: r["messages"][-1]["content"] for r in rows}
    assert answers.keys() == {train.id, yes.id}
    assert answers[train.id].endswith("<probability>0.1</probability>")
    assert (stats["selected"], stats["n_yes"], stats["n_no"], stats["recalled_by_teacher"]) == (2, 1, 1, 0)
    assert json.loads((tmp_path / "out/stats.json").read_text()) == stats
    selected = read_jsonl(tmp_path / "out/selected_trajectories.jsonl", Trajectory)
    assert [(t.question_id, t.probability) for t in selected] == [(train.id, 0.1), (yes.id, 0.9)]

    # A trajectory of a question outside the train split is a leak into SFT: refused, not filtered.
    write_jsonl(tmp_path / "t.jsonl", [_episode(train), _episode(val)])
    with pytest.raises(ValueError, match="ks-002"):
        build_sft.main(
            questions=str(tmp_path / "q.jsonl"), trajectories=[str(tmp_path / "t.jsonl")], out=str(tmp_path / "o2")
        )


def test_main_drops_episodes_that_saw_a_later_date(questions, tmp_path):
    train = next(q for q in questions if q.split == "train")  # outcome 0
    yes = dataclasses.replace(train, id="pm-001-yes", outcome=1)
    write_jsonl(tmp_path / "q.jsonl", [*questions, yes])
    seen = _episode(train, p=0.1)
    day_after = train.forecast_date + timedelta(days=1)
    seen.messages[3]["content"] = f"Fed holds\n\nThe decision of {day_after.isoformat()} was a hold."
    clean = _episode(train, p=0.3)
    clean.seed = 1
    write_jsonl(tmp_path / "t.jsonl", [seen, clean, _episode(yes, p=0.9)])
    kwargs = {"questions": str(tmp_path / "q.jsonl"), "trajectories": [str(tmp_path / "t.jsonl")], "max_brier": None}

    stats = build_sft.main(out=str(tmp_path / "a"), fetched=day_after + timedelta(days=30), **kwargs)
    selected = read_jsonl(tmp_path / "a/selected_trajectories.jsonl", Trajectory)
    assert [(t.question_id, t.probability) for t in selected] == [(train.id, 0.3), (yes.id, 0.9)]
    assert stats["saw_later_date"] == 1

    stats = build_sft.main(out=str(tmp_path / "b"), **kwargs)
    selected = read_jsonl(tmp_path / "b/selected_trajectories.jsonl", Trajectory)
    assert [(t.question_id, t.probability) for t in selected] == [(train.id, 0.1), (yes.id, 0.9)]
    assert stats["saw_later_date"] == 0


def test_main_drops_questions_the_teacher_recalls(questions, tmp_path):
    train = next(q for q in questions if q.split == "train")  # outcome 0, market 0.22
    yes = dataclasses.replace(train, id="pm-001-yes", outcome=1)
    write_jsonl(tmp_path / "q.jsonl", [*questions, yes])
    write_jsonl(tmp_path / "t.jsonl", [_episode(train, p=0.1), _episode(yes, p=0.9)])
    write_jsonl(tmp_path / "probe.jsonl", [_traj(train.id, 0, 0.02, n_tool_calls=0)])  # 0.2 from the market
    kwargs = {
        "questions": str(tmp_path / "q.jsonl"),
        "trajectories": [str(tmp_path / "t.jsonl")],
        "probe": str(tmp_path / "probe.jsonl"),
        "out": str(tmp_path / "out"),
    }
    assert build_sft.main(**kwargs)["selected"] == 2  # 0.2 from the market is under the default 0.3 gap

    # Recalled at a 0.15 gap, the NO question goes, and the YES question alone cannot be balanced: an empty
    # dataset is refused rather than written, and RL still learns what to leave out.
    with pytest.raises(ValueError, match="selected no trajectories"):
        build_sft.main(**{**kwargs, "out": str(tmp_path / "out2")}, recall_market_gap=0.15)
    assert (tmp_path / "out2/rl_excluded_ids.txt").read_text().split() == [train.id]
    assert not (tmp_path / "out2/sft.jsonl").exists()


class _FakeApi:
    def __init__(self, token, private=True):
        self.private, self.uploads = private, []

    def create_repo(self, **kwargs):
        assert kwargs["private"] is True and kwargs["repo_type"] == "dataset"

    def repo_info(self, *args, **kwargs):
        return type("Info", (), {"private": self.private})()

    def upload_folder(self, **kwargs):
        self.uploads.append(kwargs)


def test_push_uploads_privately_with_a_card(tmp_path, monkeypatch):
    for name in ("sft.jsonl", "selected_trajectories.jsonl", "rl_excluded_ids.txt"):
        (tmp_path / name).write_text("")
    stats = {"selected": 7, "n_yes": 3, "n_no": 4, "max_brier": 0.15, "per_question": 1, "max_calls_per_turn": 2}
    (tmp_path / "stats.json").write_text(json.dumps(stats))  # the keys main() writes, max_brier among them
    api = _FakeApi("t")
    monkeypatch.setenv("HF_TOKEN", "fixture-token")
    monkeypatch.setenv("HF_USER", "fixture-user")
    monkeypatch.setattr(build_sft, "HfApi", lambda token: api)

    assert build_sft.push_private(tmp_path, teacher="nebius/teacher") == "fixture-user/forecaster-sft-trajectories"
    (upload,) = api.uploads
    assert upload["repo_id"] == "fixture-user/forecaster-sft-trajectories" and upload["repo_type"] == "dataset"
    assert set(upload["allow_patterns"]) == {
        "sft.jsonl",
        "selected_trajectories.jsonl",
        "stats.json",
        "rl_excluded_ids.txt",
        "README.md",
    }
    card = (tmp_path / "README.md").read_text()
    assert "Halo Competition" in card and "nebius/teacher" in card and "7" in card

    api.private = False
    with pytest.raises(RuntimeError, match="public"):
        build_sft.push_private(tmp_path, teacher="nebius/teacher")
    monkeypatch.delenv("HF_USER")
    with pytest.raises(RuntimeError, match="HF_USER"):
        build_sft.push_private(tmp_path, teacher="nebius/teacher")


def test_export_drops_the_final_prompt_by_default_as_the_rl_environment_never_sends_it(questions):
    q = next(q for q in questions if q.id == "pm-001")
    (row,) = export_rows([_episode(q)])
    assert [m["role"] for m in row["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert all(m["content"] != FINAL_TURN_PROMPT for m in row["messages"])
    assert "<probability>" in row["messages"][-1]["content"]


def test_export_re_renders_the_question_turn_from_the_current_question(questions):
    q = next(q for q in questions if q.id == "pm-001")
    episode = _episode(q)
    episode.messages[1] = {"role": "user", "content": "The prompt the teacher saw, with a stale close date."}
    (row,) = export_rows([episode], questions={q.id: q})
    assert row["messages"][1] == {"role": "user", "content": render_question(q)}
    (untouched,) = export_rows([episode])
    assert untouched["messages"][1]["content"].startswith("The prompt the teacher saw")


def test_calibrate_rewrites_answers_with_one_map_fitted_on_every_answered_episode(tmp_path, questions):
    # Answers of 0.1 resolve YES half the time and answers of 0.9 three times in four: the fitted map lifts 0.1 to 0.5.
    train = next(q for q in questions if q.split == "train")
    low = [dataclasses.replace(train, id=f"low-{i}", outcome=i % 2) for i in range(8)]
    high = [dataclasses.replace(train, id=f"high-{i}", outcome=int(i > 0)) for i in range(4)]
    write_jsonl(tmp_path / "q.jsonl", [*low, *high])
    write_jsonl(tmp_path / "t.jsonl", [_episode(q, p=0.1) for q in low] + [_episode(q, p=0.9) for q in high])

    stats = build_sft.main(
        str(tmp_path / "q.jsonl"), [str(tmp_path / "t.jsonl")], str(tmp_path / "out"), max_brier=None, calibrate=True
    )

    kept = read_jsonl(tmp_path / "out/selected_trajectories.jsonl", Trajectory)
    lifted = {t.probability for t in kept if t.question_id.startswith("low")}
    assert lifted == {0.5}
    assert all(t.messages[-1]["content"].endswith(f"<probability>{t.probability:.2f}</probability>") for t in kept)
    assert stats["calibration"]["slope"] > 0
    rows = [json.loads(line) for line in (tmp_path / "out/sft.jsonl").read_text().splitlines()]
    assert [r["messages"][-1]["content"] for r in rows] == [t.messages[-1]["content"] for t in kept]


def test_market_weight_mixes_answers_with_the_price_and_refuses_an_unpriced_question(tmp_path, questions):
    train = next(q for q in questions if q.split == "train")
    priced = dataclasses.replace(train, id="priced", outcome=0, market_prob=0.6)
    other = dataclasses.replace(train, id="other", outcome=1, market_prob=0.9)
    write_jsonl(tmp_path / "q.jsonl", [priced, other])
    write_jsonl(tmp_path / "t.jsonl", [_episode(priced, p=0.2), _episode(other, p=0.5)])
    kwargs = {"trajectories": [str(tmp_path / "t.jsonl")], "max_brier": None, "market_weight": 0.5}

    build_sft.main(str(tmp_path / "q.jsonl"), out=str(tmp_path / "out"), **kwargs)
    kept = read_jsonl(tmp_path / "out/selected_trajectories.jsonl", Trajectory)
    assert {t.question_id: t.probability for t in kept} == {"priced": 0.4, "other": 0.7}
    assert kept[0].messages[-1]["content"].endswith(f"<probability>{kept[0].probability:.2f}</probability>")

    write_jsonl(tmp_path / "q.jsonl", [priced, dataclasses.replace(other, market_prob=None)])
    with pytest.raises(ValueError, match="other"):
        build_sft.main(str(tmp_path / "q.jsonl"), out=str(tmp_path / "refused"), **kwargs)
