import json

import pytest

from forecaster.eval import blend, run_eval
from forecaster.schema import Question, Trajectory, read_jsonl, write_jsonl
from forecaster.tests.conftest import FIXTURES
from forecaster.tests.scripted_client import ScriptedClient, turn

QUESTIONS = str(FIXTURES / "questions.jsonl")
CORPUS = str(FIXTURES / "corpus.jsonl")


def _traj(qid, p, seed=0, y=1):
    return Trajectory(
        question_id=qid,
        model="m",
        seed=seed,
        messages=[],
        probability=p,
        outcome=y,
        brier=None,
        n_tool_calls=0,
        finish="answer" if p is not None else "format_error",
    )


def test_seed_mean_averages_only_the_seeds_that_answered():
    trajs = [_traj("a", 0.2, 0), _traj("a", None, 1), _traj("a", 0.6, 2), _traj("b", None, 0), _traj("b", None, 1)]
    assert blend.seed_mean(trajs) == {"a": pytest.approx(0.4), "b": None}


def test_blend_forecast_weights_the_model_and_falls_back_to_the_side_present():
    assert blend.blend_forecast(0.8, 0.2, 0.25) == pytest.approx(0.35)
    assert blend.blend_forecast(None, 0.2, 0.25) == 0.2
    assert blend.blend_forecast(0.8, None, 0.25) == 0.8
    assert blend.blend_forecast(None, None, 0.25) == 0.5
    with pytest.raises(ValueError, match="weight"):
        blend.blend_forecast(0.8, 0.2, 1.5)


def test_score_blend_scores_blend_model_and_market_separately():
    model = {"a": 0.8, "b": None}
    market = {"a": 0.4}
    scores = blend.score_blend(model, market, {"a": 1, "b": 0}, 0.5)
    assert scores["blend_brier"] == pytest.approx(((0.6 - 1) ** 2 + 0.5**2) / 2)
    assert scores["model_brier"] == pytest.approx(((0.8 - 1) ** 2 + 0.5**2) / 2)
    assert scores["market_brier"] == pytest.approx((0.4 - 1) ** 2)
    assert scores["n"] == 2


def test_resolve_weight_follows_whichever_side_is_right():
    outcomes = {"a": 1, "b": 0}
    market = {"a": 0.5, "b": 0.5}
    assert blend.resolve_weight({"a": 0.9, "b": 0.1}, market, outcomes) == 1.0
    assert blend.resolve_weight({"a": 0.1, "b": 0.9}, market, outcomes) == 0.0


def _run(tmp_path, name, p):
    client = ScriptedClient(lambda kwargs: turn(f"<probability>{p}</probability>"))
    run_eval.main(name, "http://unused/v1", QUESTIONS, CORPUS, seeds=[0, 1], out=str(tmp_path), client=client)
    return str(tmp_path / name)


def test_main_scores_a_run_and_writes_blend_json(tmp_path):
    run_dir = _run(tmp_path, "scored", 0.3)
    result = blend.main(run_dir, QUESTIONS, weight=1.0)
    # Five resolved fixture questions with outcomes 0,1,1,0,0; at weight 1 the blend is the model.
    assert result["n"] == 5
    assert result["blend_brier"] == pytest.approx((3 * 0.3**2 + 2 * 0.7**2) / 5)
    assert result["blend_brier"] == pytest.approx(result["model_brier"])
    assert json.loads((tmp_path / "scored" / "blend.json").read_text()) == result


def test_main_fits_the_weight_on_the_other_run_only(tmp_path):
    scored = _run(tmp_path, "scored", 0.3)
    fit = tmp_path / "fit"
    fit.mkdir()
    # On the fit run the model is exactly right, so the fitted weight is 1 whatever the scored run holds.
    resolved = [q for q in read_jsonl(QUESTIONS, Question) if q.outcome is not None]
    write_jsonl(fit / "trajectories_seed0.jsonl", [_traj(q.id, float(q.outcome), y=q.outcome) for q in resolved])
    result = blend.main(scored, QUESTIONS, fit_run_dir=str(fit), fit_questions=QUESTIONS)
    assert result["weight"] == 1.0
    assert result["weight_fitted_on"] == str(fit)


def test_main_refuses_to_fit_on_the_run_it_scores(tmp_path):
    run_dir = _run(tmp_path, "scored", 0.3)
    with pytest.raises(ValueError, match="different run"):
        blend.main(run_dir, QUESTIONS, fit_run_dir=run_dir, fit_questions=QUESTIONS)
    with pytest.raises(ValueError, match="together"):
        blend.main(run_dir, QUESTIONS, fit_run_dir=run_dir)
    with pytest.raises(ValueError, match="not both"):
        blend.main(run_dir, QUESTIONS, weight=0.5, fit_run_dir=str(tmp_path), fit_questions=QUESTIONS)


def test_load_run_raises_without_trajectories(tmp_path):
    with pytest.raises(FileNotFoundError, match="trajectories_seed"):
        blend.load_run(str(tmp_path), QUESTIONS)
