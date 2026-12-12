"""A two-parameter map from an answered probability to a calibrated one, and its rewrite of an episode's answer.

The map is ``sigmoid(intercept + slope * logit(p))``, fitted on many episodes at once, so a rewritten answer
depends on what the episode said and on how such answers resolved on average, never on its own outcome.
"""

import dataclasses
import math
import re

from forecaster.metrics import brier, clamp
from forecaster.schema import Trajectory

_ANSWER = re.compile(r"(<probability>\s*)[^<]*?(\s*</probability>)")
FIT_ROUNDS = 100
MAX_STEP = 1.0
MIN_CURVATURE = 1e-12


@dataclasses.dataclass(frozen=True)
class LogitMap:
    intercept: float
    slope: float

    def __call__(self, p: float) -> float:
        p = clamp(p)
        return 1 / (1 + math.exp(-(self.intercept + self.slope * math.log(p / (1 - p)))))


def fit_logit_map(pairs: list[tuple[float, int]]) -> LogitMap:
    """The map minimizing log loss on ``pairs`` of (probability, outcome), by Newton's method. Raises when the
    pairs hold one outcome only or one probability only, which fix no slope."""
    xs = [math.log(clamp(p) / (1 - clamp(p))) for p, _ in pairs]
    ys = [y for _, y in pairs]
    if len(set(ys)) < 2 or len(set(xs)) < 2:
        raise ValueError(
            f"A calibration map needs both outcomes and more than one probability; got {len(pairs)} pairs with "
            f"outcomes {sorted(set(ys))}. Fit it on more episodes."
        )
    a, b = 0.0, 1.0
    for _ in range(FIT_ROUNDS):
        qs = [1 / (1 + math.exp(-(a + b * x))) for x in xs]
        ga = sum(q - y for q, y in zip(qs, ys, strict=True))
        gb = sum((q - y) * x for q, y, x in zip(qs, ys, xs, strict=True))
        ws = [q * (1 - q) for q in qs]
        haa, hab = sum(ws), sum(w * x for w, x in zip(ws, xs, strict=True))
        hbb = sum(w * x * x for w, x in zip(ws, xs, strict=True))
        det = haa * hbb - hab * hab
        if det <= MIN_CURVATURE:
            # Answers that resolved one way only push the fit to saturation; it has converged for the rest.
            break
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        # A full step from a poor start can overshoot into saturation, where the curvature vanishes.
        scale = min(1.0, MAX_STEP / max(abs(da), abs(db), MAX_STEP))
        a, b = a - scale * da, b - scale * db
    return LogitMap(a, b)


def rewrite_answer(traj: Trajectory, probability: float) -> Trajectory:
    """``traj`` answering ``probability``, to two decimals: the last ``<probability>`` tag of the final message,
    ``probability`` and ``brier``. Raises on an episode without a parsed answer."""
    last = traj.messages[-1]
    spans = list(_ANSWER.finditer(last.get("content") or ""))
    if traj.probability is None or not spans:
        raise ValueError(f"Trajectory {traj.question_id} seed {traj.seed} has no parsed answer to rewrite.")
    p = round(probability, 2)
    tag = spans[-1]
    content = last["content"][: tag.start()] + f"{tag.group(1)}{p:.2f}{tag.group(2)}" + last["content"][tag.end() :]
    return dataclasses.replace(
        traj,
        messages=[*traj.messages[:-1], {**last, "content": content}],
        probability=p,
        brier=None if traj.outcome is None else brier(p, traj.outcome),
    )
