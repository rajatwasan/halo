import pytest

from forecaster.schema import Trajectory
from forecaster.sft.calibration import LogitMap, fit_logit_map, rewrite_answer


def _traj(p, content, outcome=1):
    return Trajectory("q", "m", 0, [{"role": "assistant", "content": content}], p, outcome, None, 0, "answer")


def test_fit_recovers_the_resolution_rate_of_each_answer():
    pairs = [(0.05, 1)] * 30 + [(0.05, 0)] * 70 + [(0.8, 1)] * 60 + [(0.8, 0)] * 40
    calibrated = fit_logit_map(pairs)
    assert calibrated(0.05) == pytest.approx(0.3, abs=1e-6)
    assert calibrated(0.8) == pytest.approx(0.6, abs=1e-6)


def test_fit_leaves_calibrated_answers_alone():
    pairs = [(0.2, 1)] * 20 + [(0.2, 0)] * 80 + [(0.7, 1)] * 70 + [(0.7, 0)] * 30
    calibrated = fit_logit_map(pairs)
    assert calibrated.intercept == pytest.approx(0, abs=1e-6)
    assert calibrated.slope == pytest.approx(1, abs=1e-6)


def test_fit_refuses_pairs_that_fix_no_slope():
    with pytest.raises(ValueError, match="both outcomes"):
        fit_logit_map([(0.2, 1), (0.7, 1)])
    with pytest.raises(ValueError, match="more than one probability"):
        fit_logit_map([(0.2, 1), (0.2, 0)])


def test_rewrite_answer_changes_the_last_tag_and_the_score():
    traj = _traj(0.05, "Earlier I wrote <probability>0.5</probability>.\n\n<probability> 0.05 </probability>")
    out = rewrite_answer(traj, 0.504)
    assert out.messages[-1]["content"] == (
        "Earlier I wrote <probability>0.5</probability>.\n\n<probability> 0.50 </probability>"
    )
    assert out.probability == 0.5
    assert out.brier == pytest.approx(0.25)
    assert traj.messages[-1]["content"].endswith("<probability> 0.05 </probability>")


def test_rewrite_answer_refuses_an_unanswered_episode():
    with pytest.raises(ValueError, match="no parsed answer"):
        rewrite_answer(_traj(None, "no tag"), 0.5)


def test_logit_map_with_no_slope_answers_its_intercept():
    assert LogitMap(intercept=0.0, slope=0.0)(0.05) == pytest.approx(0.5)
