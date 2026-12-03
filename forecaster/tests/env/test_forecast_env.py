import json
from datetime import date

import pytest

pytest.importorskip("torch", reason="ForecastEnv subclasses Halo's environment, which imports only in the Halo image")

from forecaster.agent.prompt import SYSTEM_PROMPT, TOOLS, render_question
from forecaster.agent.tools import NO_RESULTS
from forecaster.env.forecast_env import ForecastEnv
from forecaster.schema import write_jsonl
from forecaster.tests.conftest import FIXTURES

ANSWER = "The January hold and hot inflation data argue against it.\n<probability>{p}</probability>"


@pytest.fixture
def questions_path(tmp_path, questions):
    path = tmp_path / "questions.jsonl"
    write_jsonl(path, [q for q in questions if q.split in ("train", "val")])
    return str(path)


@pytest.fixture
def build_env(questions_path):
    def build(**kwargs) -> ForecastEnv:
        return ForecastEnv(questions_path=questions_path, corpus_path=str(FIXTURES / "corpus.jsonl"), **kwargs)

    return build


def _call(name: str, **arguments) -> dict:
    return {
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
        ]
    }


def _start(env: ForecastEnv, question_id: str) -> int:
    ids, _ = env.reset(["the dataset's title cell"], [{"id": question_id}])
    return ids[0]


def _answer(env: ForecastEnv, question_id: str, text: str):
    episode = _start(env, question_id)
    return env.step([episode], [text], [{}])[0]


def test_reset_builds_index_with_forecast_date_cutoff(build_env, questions):
    env = build_env()
    ids, steps = env.reset(["the dataset's title cell"], [{"id": "pm-001"}])
    index = env.corpus_index("pm-001")
    assert index.cutoff == date(2026, 3, 1)
    assert len(index) == 2
    question = next(q for q in questions if q.id == "pm-001")
    assert [(m.role, m.content) for m in steps[0].trajectory.messages] == [
        ("system", SYSTEM_PROMPT),
        ("user", render_question(question)),
    ]


def test_tools_offered_to_the_engine_are_the_shared_schema(build_env):
    assert build_env().get_tools_schema() == TOOLS


def test_step_search_returns_only_pre_cutoff_docs(build_env):
    env = build_env()
    episode = _start(env, "pm-001")
    step = env.step([episode], [""], [_call("search", query="fed rate cut march")])[0]
    reply = step.trajectory.messages[-1]
    assert reply.role == "tool"
    assert "https://example.com/fed-holds-january" in reply.content
    assert "https://example.com/fed-day-before" in reply.content
    for leaked in ("fed-on-forecast-date", "fed-decision", "undated-fed-explainer"):
        assert leaked not in reply.content
    assert not step.done


def test_search_returns_at_most_k_docs(build_env):
    env = build_env(k=1)
    episode = _start(env, "pm-001")
    step = env.step([episode], [""], [_call("search", query="fed rate cut march")])[0]
    assert step.trajectory.messages[-1].content.count("url: ") == 1


@pytest.mark.parametrize("url", ["https://example.com/never-seen", "https://example.com/fed-decision"])
def test_step_read_unknown_url_returns_error_text(build_env, url):
    env = build_env(tool_error_penalty=0.02)
    episode = _start(env, "pm-001")
    step = env.step([episode], [""], [_call("read", url=url)])[0]
    reply = step.trajectory.messages[-1]
    assert reply.role == "tool"
    assert reply.content.startswith("Error: ")
    assert "Fed keeps rates unchanged" not in reply.content
    assert not step.done
    assert step.reward == pytest.approx(-0.02)


def test_step_read_returns_the_document(build_env):
    env = build_env()
    episode = _start(env, "pm-001")
    step = env.step([episode], [""], [_call("read", url="https://example.com/fed-holds-january")])[0]
    assert "signaling no rush to cut rates" in step.trajectory.messages[-1].content


def test_search_over_an_empty_corpus_answers_without_a_tool_error(build_env):
    env = build_env(tool_error_penalty=0.02)
    episode = _start(env, "ks-002")
    assert len(env.corpus_index("ks-002")) == 0
    step = env.step([episode], [""], [_call("search", query="cpi august")])[0]
    assert step.trajectory.messages[-1].content == NO_RESULTS
    assert step.reward == 0.0
    step = env.step([episode], [ANSWER.format(p="0.6")], [{}])[0]
    assert step.done
    assert step.trajectory.total_reward == pytest.approx(1 - (0.6 - 1) ** 2)


def test_concurrent_episodes_search_their_own_corpus(build_env):
    env = build_env()
    ids, _ = env.reset(["a", "b"], [{"id": "pm-001"}, {"id": "ks-002"}])
    call = _call("search", query="fed rate cut march")
    fed, cpi = env.step(ids, ["", ""], [call, call])
    assert "fed-holds-january" in fed.trajectory.messages[-1].content
    assert cpi.trajectory.messages[-1].content == NO_RESULTS


def test_grade_valid_answer(build_env):
    env = build_env()
    step = _answer(env, "ks-002", ANSWER.format(p="0.8"))
    assert step.done and not step.truncated
    assert step.trajectory.total_reward == pytest.approx(0.96)
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["reward/objective"] == pytest.approx(0.96)
    assert metrics["outcome/format_valid"] == 1.0
    assert metrics["outcome/brier"] == pytest.approx(0.04)
    assert metrics["outcome/probability"] == pytest.approx(0.8)


def test_grade_scores_against_the_question_outcome(build_env):
    step = _answer(build_env(), "pm-001", ANSWER.format(p="0.8"))
    assert step.trajectory.total_reward == pytest.approx(1 - 0.8**2)


@pytest.mark.parametrize(
    "answer",
    [
        "I think 70%",
        "<probability>70%</probability>",
        "<probability>1.3</probability>",
        "<probability>nan</probability>",
    ],
)
def test_grade_invalid_answer_is_zero(build_env, answer):
    env = build_env(format_reward=0.1)
    step = _answer(env, "ks-002", answer)
    assert step.done
    assert step.trajectory.total_reward == 0.0
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["outcome/format_valid"] == 0.0
    assert "outcome/brier" not in metrics


def test_two_tags_grade_the_last(build_env):
    step = _answer(build_env(), "ks-002", "<probability>0.2</probability> no, <probability>0.9</probability>")
    assert step.trajectory.total_reward == pytest.approx(1 - 0.1**2)


def test_format_reward_pays_a_parsed_answer(build_env):
    env = build_env(format_reward=0.1)
    step = _answer(env, "ks-002", ANSWER.format(p="0.8"))
    assert step.trajectory.total_reward == pytest.approx(0.96 + 0.1)
    assert env.rollout_metrics(step.trajectory)["reward/format"] == pytest.approx(0.1)


def test_episode_stops_at_max_turns(build_env):
    env = build_env()
    assert env.max_turns == 6
    episode = _start(env, "pm-001")
    for turn in range(6):
        step = env.step([episode], [""], [_call("search", query="fed rate cut")])[0]
        assert step.done == (turn == 5)
    assert step.truncated
    assert step.trajectory.total_reward == 0.0
    assert env.rollout_metrics(step.trajectory)["outcome/format_valid"] == 0.0


def test_searching_earns_nothing_by_default(build_env):
    env = build_env()
    episode = _start(env, "pm-001")
    assert env.step([episode], [""], [_call("search", query="fed rate cut")])[0].reward == 0.0


def test_env_does_not_define__compute_reward():
    assert not hasattr(ForecastEnv, "_compute_reward")


def test_outcome_and_market_price_never_reach_the_conversation(build_env, questions):
    env = build_env()
    episode = _start(env, "pm-001")
    env.step([episode], [""], [_call("search", query="fed rate cut march")])
    step = env.step([episode], [ANSWER.format(p="0.3")], [{}])[0]
    question = next(q for q in questions if q.id == "pm-001")
    shown = "\n".join(m.content for m in step.trajectory.messages if m.role != "assistant")
    assert str(question.market_prob) not in shown
    assert "outcome" not in shown.lower()
    sample = env._scoring_sample(step.trajectory)
    assert sample.reference is None
    assert not sample.facts
    assert set(step.trajectory.info["context"]) == {"id"}


@pytest.mark.parametrize(
    "text",
    [
        "I think 70%.",
        "<probability>1.3</probability>",
        "<probability>0.2</probability> <probability>70%</probability>",
    ],
)
def test_an_unparseable_answer_is_no_answer_to_an_external_scorer(build_env, text):
    env = build_env()
    step = _answer(env, "pm-001", text)
    assert step.done
    assert env._scoring_sample(step.trajectory).final_answer is None


def test_a_parseable_answer_is_what_an_external_scorer_reads(build_env):
    env = build_env()
    step = _answer(env, "pm-001", ANSWER.format(p="0.3"))
    assert env._scoring_sample(step.trajectory).final_answer == ANSWER.format(p="0.3")


def test_a_refused_read_does_not_spend_the_read_budget(build_env):
    env = build_env(tool_budgets={"read": 1})
    episode = _start(env, "pm-001")
    env.step([episode], [""], [_call("read", url="https://example.com/invented")])
    step = env.step([episode], [""], [_call("read", url="https://example.com/fed-holds-january")])[0]
    reply = step.trajectory.messages[-1].content
    assert "https://example.com/fed-holds-january" in reply
    assert "budget" not in reply


def test_a_cut_off_turn_is_asked_for_a_call_or_the_answer(build_env):
    env = build_env(max_length_cutoff_recoveries=1)
    episode = _start(env, "pm-001")
    step = env.step([episode], ["The January hold argues"], [{"finish_reason": "length"}])[0]
    assert not step.done
    nudge = step.trajectory.messages[-1]
    assert nudge.role == "user"
    assert "final answer" in nudge.content


def test_held_out_questions_are_refused_at_construction(tmp_path, questions):
    path = tmp_path / "all.jsonl"
    write_jsonl(path, questions)
    with pytest.raises(ValueError, match="held-out"):
        ForecastEnv(questions_path=str(path), corpus_path=str(FIXTURES / "corpus.jsonl"))


def test_an_unresolved_question_is_refused_at_construction(tmp_path, questions):
    question = next(q for q in questions if q.outcome is None)
    path = tmp_path / "unresolved.jsonl"
    write_jsonl(path, [type(question)(**{**vars(question), "split": "train"})])
    with pytest.raises(ValueError, match="outcome"):
        ForecastEnv(questions_path=str(path), corpus_path=str(FIXTURES / "corpus.jsonl"))


@pytest.mark.parametrize("context", [{"id": "no-such-question"}, {}, None])
def test_reset_refuses_a_row_naming_no_known_question(build_env, context):
    with pytest.raises(ValueError, match="context_fields"):
        build_env().reset(["title"], [context])


def test_an_unknown_environment_option_raises(build_env):
    with pytest.raises(TypeError):
        build_env(corpus_dir="typo")
