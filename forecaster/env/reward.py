"""The forecasting reward: how one final probability is scored against the question's outcome."""

from forecaster.metrics import brier


def brier_reward(probability: float | None, outcome: int) -> float:
    """``1 - (p - y)**2`` in [0, 1] for a parsed probability; 0 for a missing or malformed answer."""
    return 0.0 if probability is None else 1.0 - brier(probability, outcome)
