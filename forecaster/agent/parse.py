"""Reading the agent's final probability out of its answer text."""

import math
import re

from forecaster.metrics import clamp

_ANSWER = re.compile(r"<probability>\s*([^<]*?)\s*</probability>")


def parse_probability(text: str | None) -> float | None:
    """Return the last ``<probability>`` value clamped to [0.01, 0.99], or ``None`` when absent or not in [0, 1]."""
    if not text:
        return None
    found = _ANSWER.findall(text)
    if not found:
        return None
    try:
        p = float(found[-1])
    except ValueError:
        return None
    if math.isnan(p) or not 0.0 <= p <= 1.0:
        return None
    return clamp(p)
