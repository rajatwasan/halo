"""Forecast scoring: Brier, log-loss, calibration error and the per-run summary the eval and Space read."""

import math

from forecaster.schema import Trajectory

P_MIN = 0.01
P_MAX = 0.99
INVALID_STRICT_P = 0.5


def clamp(p: float) -> float:
    return min(max(p, P_MIN), P_MAX)


def brier(p: float, y: int) -> float:
    return (clamp(p) - y) ** 2


def log_loss(p: float, y: int) -> float:
    p = clamp(p)
    return -math.log(p if y == 1 else 1 - p)


def ece(ps: list[float], ys: list[int], bins: int = 10) -> float:
    """Expected calibration error over ``bins`` equal-width probability bins (p == 1.0 falls in the last bin)."""
    if not ps:
        return 0.0
    buckets: dict[int, list[tuple[float, int]]] = {}
    for p, y in zip(ps, ys, strict=True):
        buckets.setdefault(min(int(p * bins), bins - 1), []).append((p, y))
    total = len(ps)
    return sum(
        len(b) / total * abs(sum(p for p, _ in b) / len(b) - sum(y for _, y in b) / len(b)) for b in buckets.values()
    )


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def summarize(trajs: list[Trajectory], market: dict[str, float] | None = None) -> dict:
    """Score resolved trajectories.

    ``brier`` averages valid answers only; ``brier_strict`` scores an invalid answer as p=0.5 so format failures
    cannot hide. ``market_brier`` scores the market price on the same valid questions that have one.
    """
    resolved = [t for t in trajs if t.outcome is not None]
    valid = [t for t in resolved if t.probability is not None]
    ps = [clamp(t.probability) for t in valid]
    ys = [t.outcome for t in valid]
    market_scores = [brier(market[t.question_id], t.outcome) for t in valid if market and t.question_id in market]
    return {
        "n": len(resolved),
        "n_valid": len(valid),
        "format_fail_rate": 1 - len(valid) / len(resolved) if resolved else 0.0,
        "brier": _mean([brier(p, y) for p, y in zip(ps, ys, strict=True)]),
        "brier_strict": _mean(
            [brier(t.probability if t.probability is not None else INVALID_STRICT_P, t.outcome) for t in resolved]
        ),
        "log_loss": _mean([log_loss(p, y) for p, y in zip(ps, ys, strict=True)]),
        "ece": ece(ps, ys),
        "mean_tool_calls": _mean([t.n_tool_calls for t in resolved]),
        "market_brier": _mean(market_scores),
    }
